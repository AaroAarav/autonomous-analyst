# services/backend/schemas.py
from pydantic import BaseModel, Field
from typing import List, Dict, Any

class DetectionIngestRequest(BaseModel):
    """
    Validates payload structured data coming from ingestion edge workers.
    """
    label: str = Field(..., example="person", description="YOLO classified string")
    confidence: float = Field(..., ge=0.0, le=1.0, example=0.895)
    bbox: List[int] = Field(..., min_items=4, max_items=4, description="[x_min, y_min, x_max, y_max]")
    crop_path: str = Field(..., description="Absolute local path to saved image crop asset")

class SearchQueryRequest(BaseModel):
    """
    Validates search payloads coming from frontend analysts.
    """
    text_query: str = Field(..., example="A red delivery vehicle")
    limit: int = Field(default=3, ge=1, le=10)

class GenericResponse(BaseModel):
    """
    Standardized API output format envelope.
    """
    success: bool
    message: str
    data: Any = None