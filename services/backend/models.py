# services/backend/models.py
from sqlalchemy import Column, String, Float, Integer, Text, Boolean, DateTime
from datetime import datetime
from services.backend.sql_database import Base

class EventLog(Base):
    """
    SQLAlchemy schema for the persistent audit trail.
    """
    __tablename__ = "event_logs"

    id = Column(String, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    label = Column(String, index=True)
    confidence = Column(Float)
    crop_path = Column(String)
    
    # Cognitive Agent Data
    risk_score = Column(Integer, index=True)
    analysis_reasoning = Column(Text)
    alert_triggered = Column(Boolean, default=False)