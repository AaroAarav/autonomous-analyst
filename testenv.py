# test_env.py
from core.config import settings
from core.logger import log

def test_system():
    log.info(f"Starting {settings.PROJECT_NAME}")
    log.debug(f"Current Environment: {settings.ENVIRONMENT}")
    log.warning(f"Detection Threshold set to: {settings.YOLO_CONFIDENCE_THRESHOLD}")
    
    # Intentional error to test traceback logging
    try:
        x = 1 / 0
    except ZeroDivisionError as e:
        log.error(f"System logic error: {e}")

if __name__ == "__main__":
    test_system()