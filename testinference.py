# test_inference.py
import cv2
import time
from core.logger import log
from services.ingestion.stream_reader import ThreadedVideoStream
from services.ingestion.processor import FrameProcessor
from services.ingestion.detector import YOLODetector

def run_detection_pipeline():
    stream = ThreadedVideoStream(source=0, queue_size=5).start()
    processor = FrameProcessor(target_width=640, skip_frames=4)
    detector = YOLODetector(model_name="yolov8n.pt")
    
    time.sleep(1.0)
    log.info("System Live. Initializing Inference Processing Engine...")

    # STATE PERSISTENCE: Cache the last known detections to stop flashing
    latest_detections = []

    try:
        while True:
            frame = stream.read()
            if frame is None:
                continue

            processed_frame, should_analyze = processor.process(frame)

            # Only run heavy GPU inference on gated frames
            if should_analyze:
                start_inf = time.time()
                # Update our cache with the newest data
                latest_detections = detector.detect(processed_frame)
                
                if latest_detections:
                    elapsed_inf = (time.time() - start_inf) * 1000
                    log.debug(f"Detected {len(latest_detections)} items in {elapsed_inf:.2f}ms")

            # DRAWING LOGIC: Draw the cached boxes on EVERY frame
            for item in latest_detections:
                x1, y1, x2, y2 = item["bbox"]
                cv2.rectangle(processed_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(processed_frame, f"{item['label']} ({item['confidence']:.2f})", 
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Metric Display
            cv2.putText(processed_frame, f"System Engine FPS: {processor.get_fps()}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Multi-Modal System Phase 3 Verification", processed_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as e:
        log.critical(f"System Engine Crashed: {e}", exc_info=True)
    finally:
        stream.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    run_detection_pipeline()