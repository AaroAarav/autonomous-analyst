# services/agent/state.py
from typing import TypedDict, List, Dict, Any

class AnalystState(TypedDict):
    """
    The shared memory object passed between all LangGraph nodes.
    """
    # Inputs from FastAPI
    event_id: str
    label: str
    confidence: float
    crop_path: str
    
    # Mutated by Context Node
    historical_context: List[Dict[str, Any]]
    
    # Mutated by Risk Node
    risk_score: int
    analysis_reasoning: str
    
    # Mutated by Alert Node
    alert_triggered: bool