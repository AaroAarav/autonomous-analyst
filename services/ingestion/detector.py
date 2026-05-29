# services/ingestion/detector.py
import os
import uuid
from typing import Dict, Any, List, Tuple
import cv2
import numpy as np
from ultralytics import YOLO
from core.logger import log
from core.config import settings

class YOLODetector:
    """
    Encapsulates YOLOv8 GPU inference, coordinate scaling,
    ROI extraction, and structured metadata production.
    """
    def __init__(self, model_name: str = "yolov8n.pt", crop_dir: str = "storage/crops"):
        self.crop_dir = crop_dir
        os.makedirs(self.crop_dir, exist_ok=True)
        
        log.info(f"Loading YOLO model weights: {model_name}...")
        # Automatically downloads weights on initialization if missing
        self.model = YOLO(model_name)
        
        # Pull threshold from global settings built in Phase 1
        self.conf_threshold = settings.YOLO_CONFIDENCE_THRESHOLD
        log.info(f"YOLODetector initialized with confidence threshold: {self.conf_threshold}")

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Executes inference on a single frame.
        Performs GPU memory mapping, confidence filtering, and ROI processing.
        
        Returns a list of structured metadata objects for every valid target.
        """
        # Run inference. 'device=0' forces execution on CUDA GPU 0.
        # verbose=False suppresses standard output spamming to keep logs clean.
        results = self.model.predict(
            source=frame, 
            conf=self.conf_threshold, 
            device=0, 
            verbose=False
        )
        
        detections_metadata: List[Dict[str, Any]] = []
        if not results:
            return detections_metadata

        result = results[0]  # Single frame inference scenario
        boxes = result.boxes

        for box in boxes:
            # Extract raw coordinate values from GPU tensor to CPU memory space
            # coordinates: [x_min, y_min, x_max, y_max]
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0].cpu().numpy())
            class_id = int(box.cls[0].cpu().numpy())
            class_name = self.model.names[class_id]

            x_min, y_min, x_max, y_max = xyxy

            # Visual safety validation: prevent zero-sized array extractions
            if (x_max - x_min) <= 0 or (y_max - y_min) <= 0:
                continue

            # Process Region of Interest (ROI)
            crop_filename, crop_path = self._extract_and_save_roi(frame, xyxy, class_name)

            # Construct system telemetry payload
            metadata = {
                "detection_id": str(uuid.uuid4()),
                "label": class_name,
                "confidence": round(conf, 4),
                "bbox": [int(x_min), int(y_min), int(x_max), int(y_max)],
                "crop_filename": crop_filename,
                "crop_path": crop_path,
                "image_dimensions": {
                    "width": frame.shape[1],
                    "height": frame.shape[0]
                }
            }
            detections_metadata.append(metadata)
            
        return detections_metadata

    def _extract_and_save_roi(self, frame: np.ndarray, xyxy: np.ndarray, label: str) -> Tuple[str, str]:
        """
        Slices the raw frame matrix to isolate the object, 
        and flushes the JPEG binary representation to non-volatile disk storage.
        """
        x_min, y_min, x_max, y_max = xyxy
        
        # Slice image array (Height, Width, Channels)
        cropped_img = frame[y_min:y_max, x_min:x_max]
        
        # Create non-colliding distinct identifier
        filename = f"{label}_{uuid.uuid4().hex[:8]}.jpg"
        absolute_path = os.path.abspath(os.path.join(self.crop_dir, filename))
        
        # Save array image directly to storage disk cache
        cv2.imwrite(absolute_path, cropped_img)
        
        return filename, absolute_path