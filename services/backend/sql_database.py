# services/backend/sql_database.py
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from core.config import settings
from core.logger import log

try:
    engine = create_engine(settings.POSTGRES_URI, pool_pre_ping=True)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base = declarative_base()
    log.info("PostgreSQL engine initialized successfully.")
except Exception as e:
    log.error(f"Failed to connect to PostgreSQL: {e}")