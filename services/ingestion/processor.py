# services/ingestion/processor.py
import time
import cv2
import numpy as np
from core.logger import log

class FrameProcessor:
    """
    Handles frame transformations, resizing, and FPS calculation.
    """
    def __init__(self, target_width: int = 640, skip_frames: int = 2):
        self.target_width = target_width
        self.skip_frames = skip_frames
        self.frame_count = 0
        self.start_time = time.time()

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        """
        Resizes frame and decides if it should be sent to the AI.
        Returns: (Processed Frame, Should_Process_Flag)
        """
        self.frame_count += 1
        
        # Resize for faster YOLO inference later (maintaining aspect ratio)
        h, w = frame.shape[:2]
        aspect_ratio = h / w
        target_height = int(self.target_width * aspect_ratio)
        resized_frame = cv2.resize(frame, (self.target_width, target_height))

        # Frame Gating: Only process 1 out of every N frames
        process_this_frame = (self.frame_count % self.skip_frames == 0)
        
        return resized_frame, process_this_frame

    def get_fps(self) -> float:
        """Calculates effective processing FPS."""
        elapsed_time = time.time() - self.start_time
        if elapsed_time > 0:
            return round(self.frame_count / elapsed_time, 2)
        return 0.0