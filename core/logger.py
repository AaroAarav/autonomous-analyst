# core/logger.py
import sys
from loguru import logger
from core.config import settings

def setup_logger():
    """
    Configures the global logger.
    In production, logs should often be serialized as JSON.
    In development, we want readable colored console output.
    """
    # Remove default handler
    logger.remove()

    if settings.ENVIRONMENT == "production":
        # Production: JSON format, only INFO and above
        logger.add(
            sys.stdout,
            serialize=True,
            level="INFO",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}"
        )
    else:
        # Development: Colorful, readable, DEBUG level allowed
        logger.add(
            sys.stdout,
            colorize=True,
            level="DEBUG",
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
        )
    
    return logger

# Create the globally accessible logger
log = setup_logger()