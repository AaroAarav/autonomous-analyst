# services/backend/main.py
from contextlib import asynccontextmanager
from fastapi import FastAPI, BackgroundTasks, HTTPException, status
from core.logger import log
from core.config import settings
from services.backend.schemas import DetectionIngestRequest, SearchQueryRequest, GenericResponse
from services.vector_store.embedder import MultimodalEmbedder
from services.vector_store.database import VectorDB

# Initialize global placeholders
embedder: MultimodalEmbedder = None
db: VectorDB = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages startup and shutdown lifecycle events.
    Ensures DB locks and ML weights are only loaded by the active worker process.
    """
    global embedder, db
    log.info("API Startup: Initializing ML Models and Database Hooks...")
    try:
        embedder = MultimodalEmbedder()
        db = VectorDB()
        log.info("All persistent resources successfully bound.")
    except Exception as e:
        log.critical(f"Failed to bind core system components: {e}")
        raise e
        
    yield  # The server accepts live HTTP requests during this yield phase
    
    log.info("API Shutdown: Releasing hardware and storage locks...")

# Pass the lifespan manager to the FastAPI application instance
app = FastAPI(
    title=settings.PROJECT_NAME,
    version="1.0.0",
    description="Central Orchestration Web Gateway for the Multi-Modal System",
    lifespan=lifespan
)

def async_vector_pipeline_worker(payload: DetectionIngestRequest):
    """Background worker for heavy vectorization."""
    try:
        log.info(f"Background worker processing crop asset: {payload.label}")
        vector = embedder.embed_image(payload.crop_path)
        
        metadata = {
            "label": payload.label,
            "confidence": payload.confidence,
            "bbox": payload.bbox,
            "crop_path": payload.crop_path
        }
        
        db.insert_detection(vector, metadata)
        log.info(f"Vector pipeline finalized index for: {payload.label}")
    except Exception as e:
        log.error(f"Background pipeline crashed: {e}")

@app.get("/health", status_code=status.HTTP_200_OK, response_model=GenericResponse)
async def health_check():
    return GenericResponse(success=True, message="Core engine online.")

@app.post("/api/v1/ingest", status_code=status.HTTP_202_ACCEPTED, response_model=GenericResponse)
async def ingest_detection(payload: DetectionIngestRequest, background_tasks: BackgroundTasks):
    log.debug(f"Ingestion event received: {payload.label}")
    background_tasks.add_task(async_vector_pipeline_worker, payload)
    return GenericResponse(success=True, message="Payload accepted for background processing.")

@app.post("/api/v1/search", status_code=status.HTTP_200_OK, response_model=GenericResponse)
async def semantic_search(payload: SearchQueryRequest):
    try:
        log.info(f"Executing semantic lookup: '{payload.text_query}'")
        text_vector = embedder.embed_text(payload.text_query)
        search_hits = db.search(text_vector, limit=payload.limit)
        
        return GenericResponse(
            success=True,
            message="Search completed.",
            data=search_hits
        )
    except Exception as e:
        log.error(f"Semantic search failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Vector engine encountered an error."
        )