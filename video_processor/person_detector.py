"""
Detects biller/person presence at the billing counter using YOLOv8.
Uses the pretrained COCO model which already detects 'person' (class 0).
"""

import cv2
from utils.logger import setup_logger

logger = setup_logger("person_detector")

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.warning("ultralytics not installed — person detection disabled.")


class PersonDetector:
    """Detects whether a person is present at the counter station."""

    def __init__(self, config: dict):
        self.counter_roi = config["video"]["counter_roi"]
        self.confidence_thresh = config["detection"]["person_confidence"]

        if YOLO_AVAILABLE:
            self.model = YOLO("yolov8n.pt")  # Pretrained COCO — lightweight
            logger.info("Person detector initialized with YOLOv8n.")
        else:
            self.model = None
            logger.warning("Person detection running in stub mode (no YOLO).")

    def detect(self, frame, timestamp_ms: float) -> dict:
        """
        Detect persons in the counter region.

        Args:
            frame: BGR video frame.
            timestamp_ms: Frame timestamp in epoch milliseconds.

        Returns:
            dict with keys: present, count, persons, timestamp_ms
        """
        if self.model is None:
            # Stub: assume person is always present when no model
            return {
                "present": True,
                "count": 1,
                "persons": [{"bbox": [0, 0, 100, 100], "confidence": 0.99}],
                "timestamp_ms": timestamp_ms,
            }

        x1, y1, x2, y2 = self.counter_roi
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        roi_frame = frame[y1:y2, x1:x2]

        if roi_frame.size == 0:
            return {
                "present": False,
                "count": 0,
                "persons": [],
                "timestamp_ms": timestamp_ms,
            }

        # Detect only person class (class 0 in COCO)
        results = self.model(roi_frame, verbose=False, classes=[0])
        persons = []

        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf >= self.confidence_thresh:
                    bbox = box.xyxy[0].tolist()
                    persons.append({"bbox": bbox, "confidence": conf})

        return {
            "present": len(persons) > 0,
            "count": len(persons),
            "persons": persons,
            "timestamp_ms": timestamp_ms,
        }
