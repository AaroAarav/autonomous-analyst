# core/config.py
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    """
    Centralized configuration management.
    Reads from environment variables or a .env file.
    """
    # Project Info
    PROJECT_NAME: str = "Autonomous Analyst System"
    ENVIRONMENT: str = Field(default="development", description="dev, staging, or prod")
    ALERT_WEBHOOK_URL: str = ""
    
    # Defaults for running scripts locally on Windows
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    POSTGRES_URI: str = "postgresql://postgres:Aarokek@localhost:5433/analyst_db"
    
    # Model configs
    YOLO_CONFIDENCE_THRESHOLD: float = 0.5
    
    # Tells Pydantic to read from our local .env file
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

# Instantiate settings to be imported across the app
settings = Settings()