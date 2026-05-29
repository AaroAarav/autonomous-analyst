# services/ingestion/stream_reader.py
import cv2
import threading
import queue
import time
from typing import Optional
import numpy as np
from core.logger import log

class ThreadedVideoStream:
    """
    A multi-threaded video stream reader.
    Continuously pulls frames into a bounded queue to prevent memory leaks.
    """
    def __init__(self, source: str | int = 0, queue_size: int = 5):
        self.source = source
        self.capture = cv2.VideoCapture(source)
        
        if not self.capture.isOpened():
            log.error(f"Failed to open video source: {source}")
            raise ValueError(f"Cannot open video source: {source}")
            
        # Bounded queue: If processing is slower than reading, 
        # we don't want to store infinite frames and crash RAM.
        self.Q = queue.Queue(maxsize=queue_size)
        self.stopped = False
        
        # Thread setup
        self.thread = threading.Thread(target=self._update, args=())
        self.thread.daemon = True  # Ensures thread dies when main program exits

    def start(self):
        """Starts the background thread."""
        log.info(f"Starting video stream from source: {self.source}")
        self.thread.start()
        return self

    def _update(self):
        """Internal method run by the daemon thread."""
        while not self.stopped:
            if not self.Q.full():
                grabbed, frame = self.capture.read()
                
                if not grabbed:
                    log.warning("Lost frame or end of stream.")
                    self.stop()
                    break
                
                self.Q.put(frame)
            else:
                # If queue is full, sleep briefly to prevent CPU thrashing
                time.sleep(0.01)

    def read(self) -> Optional[np.ndarray]:
        """Returns the next frame in the queue."""
        if not self.Q.empty():
            return self.Q.get()
        return None

    def stop(self):
        """Stops the thread and releases hardware resources."""
        log.info("Stopping video stream...")
        self.stopped = True
        self.thread.join()
        self.capture.release()