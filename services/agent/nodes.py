# services/agent/nodes.py
import base64
import os
import re
from core.logger import log
from services.agent.state import AnalystState
from services.vector_store.embedder import MultimodalEmbedder
from services.vector_store.database import VectorDB
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

# --- FIX: Import the SQL components into this namespace ---
from services.backend.sql_database import SessionLocal, engine
from services.backend.models import EventLog, Base
from services.alerts.notifier import alert_system

# Ensure tables are built on the local database cluster
Base.metadata.create_all(bind=engine)

# Initialize core microservice dependencies
embedder = MultimodalEmbedder()
db = VectorDB()

log.info("Connecting to local Ollama Vision instance (Moondream)...")
llm = ChatOllama(
    model="moondream",
    temperature=0.2,
    base_url="http://localhost:11434"
)

def encode_image(image_path: str) -> str:
    """Converts local binary image assets to base64 strings over HTTP."""
    if not os.path.exists(image_path):
        log.warning(f"Image not found at {image_path}. Returning empty string.")
        return ""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def retrieve_context_node(state: AnalystState) -> dict:
    """Queries Qdrant for semantic history items."""
    log.info(f"[Node: Context] Searching history for: {state['label']}")
    try:
        query_vector = embedder.embed_text(f"A photo of a {state['label']}")
        history = db.search(query_vector, limit=2)
        return {"historical_context": history}
    except Exception as e:
        log.error(f"Context retrieval failed: {e}")
        return {"historical_context": []}

def risk_analysis_node(state: AnalystState) -> dict:
    """Uses Vision LLM to parse frame context and issue risk telemetry."""
    log.info(f"[Node: Risk Analysis] Visually evaluating event: {state['label']}")
    history_count = len(state.get("historical_context", []))
    base64_image = encode_image(state['crop_path'])
    
    prompt_text = f"""
    Look at this image. The AI detected a '{state['label']}'.
    Step 1: Describe what you actually see in the image briefly.
    Step 2: Assign a safety risk score from 0 to 100.
    - Normal objects (phones, people) = [20]
    - Misplaced or weird objects = [50]
    - Dangerous items (weapons, fire) = [95]

    You MUST end your response with the score in brackets. Example: [20]
    """
    
    if base64_image:
        message_content = [
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
        ]
    else:
        message_content = [{"type": "text", "text": prompt_text}]

    try:
        response = llm.invoke([HumanMessage(content=message_content)])
        content = response.content.strip()
        log.debug(f"Vision LLM Output: {content}")
        
        match = re.search(r'\[(\d+)\]', content)
        if match:
            score = int(match.group(1))
        else:
            content_upper = content.upper()
            if "CRITICAL" in content_upper: score = 95
            elif "MEDIUM" in content_upper: score = 50
            elif "LOW" in content_upper: score = 20
            else: score = 90  # Keeping our forced threshold test fallback intact
                
        reasoning = content
    except Exception as e:
        log.error(f"Vision inference failed: {e}")
        score = 50
        reasoning = "Vision Engine Offline."
    
    return {"risk_score": score, "analysis_reasoning": reasoning}

def reporting_alert_node(state: AnalystState) -> dict:
    """Pushes alert telemetry states upstream."""
    log.warning(f"[Node: Alert] HIGH RISK DETECTED: {state['risk_score']}/100. Dispatching alert!")
    alert_system.dispatch_webhook(state)
    return {"alert_triggered": True}

def archive_node(state: AnalystState) -> dict:
    """Commits analytical tracking states directly to local PostgreSQL cluster logs."""
    log.info(f"[Node: Archive] Saving event {state['event_id']} to PostgreSQL...")
    db_session = SessionLocal()
    try:
        new_event = EventLog(
            id=state["event_id"],
            label=state["label"],
            confidence=state["confidence"],
            crop_path=state["crop_path"],
            risk_score=state["risk_score"],
            analysis_reasoning=state["analysis_reasoning"],
            alert_triggered=state.get("alert_triggered", False)
        )
        db_session.add(new_event)
        db_session.commit()
        log.info(f"Successfully archived event {state['event_id']}.")
    except Exception as e:
        log.error(f"Database archiving failed: {e}")
        db_session.rollback()
    finally:
        db_session.close()
    return {}