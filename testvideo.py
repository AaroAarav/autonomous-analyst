# test_video.py
import cv2
import time
from core.logger import log
from services.ingestion.stream_reader import ThreadedVideoStream
from services.ingestion.processor import FrameProcessor

def run_pipeline():
    # 0 is the default laptop webcam. Change to an RTSP string if using IP cam.
    stream = ThreadedVideoStream(source=0, queue_size=5).start()
    processor = FrameProcessor(target_width=640, skip_frames=3)
    
    # Give the camera a second to warm up
    time.sleep(1.0)
    
    log.info("Starting processing loop. Press 'q' to quit.")
    
    try:
        while True:
            frame = stream.read()
            if frame is None:
                continue

            processed_frame, should_analyze = processor.process(frame)

            # Draw metadata on the frame
            fps = processor.get_fps()
            status = "AI Active" if should_analyze else "Skipping"
            color = (0, 255, 0) if should_analyze else (0, 0, 255)

            cv2.putText(processed_frame, f"FPS: {fps}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(processed_frame, f"Status: {status}", (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.imshow("Ingestion Pipeline Test", processed_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except Exception as e:
        log.error(f"Pipeline crashed: {e}")
    finally:
        stream.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    run_pipeline()