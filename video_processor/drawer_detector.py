"""
Detects whether the cash drawer is open or closed.

Methods:
  - Primary: YOLOv8 custom-trained model (if available at models/drawer_detector.pt)
  - Fallback: Background subtraction + contour analysis heuristic
"""

import cv2
import numpy as np
from utils.logger import setup_logger

logger = setup_logger("drawer_detector")

# Try importing YOLO; if unavailable, fall back to heuristic only
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.warning("ultralytics not installed — using heuristic drawer detection.")


class DrawerDetector:
    """Detects cash drawer open/close state from video frames."""

    def __init__(self, config: dict):
        self.roi = config["video"]["drawer_roi"]  # [x1, y1, x2, y2]
        self.threshold = config["detection"]["drawer_open_threshold"]
        self.prev_state = "closed"
        self.state_change_ts = None
        self.use_ml = False

        # Try loading a fine-tuned YOLO model
        if YOLO_AVAILABLE:
            try:
                self.model = YOLO("models/drawer_detector.pt")
                self.use_ml = True
                logger.info("Loaded YOLO drawer detection model.")
            except Exception:
                logger.info("No custom YOLO model found — using heuristic fallback.")
                self.model = None

        if not self.use_ml:
            self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=500, varThreshold=50
            )
            self._stable_frames = 0
            logger.info("Drawer detector initialized with heuristic method.")

    def detect(self, frame, timestamp_ms: float) -> dict:
        """
        Detect drawer state from a video frame.

        Args:
            frame: BGR video frame (numpy array).
            timestamp_ms: Frame timestamp in epoch milliseconds.

        Returns:
            dict with keys: state, confidence, state_changed, change_timestamp_ms
        """
        x1, y1, x2, y2 = self.roi
        h, w = frame.shape[:2]

        # Clamp ROI to frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        roi_frame = frame[y1:y2, x1:x2]

        if roi_frame.size == 0:
            return {
                "state": self.prev_state,
                "confidence": 0.0,
                "state_changed": False,
                "change_timestamp_ms": self.state_change_ts,
            }

        if self.use_ml:
            return self._detect_ml(roi_frame, timestamp_ms)
        else:
            return self._detect_heuristic(roi_frame, timestamp_ms)

    def _detect_ml(self, roi_frame, timestamp_ms: float) -> dict:
        """Detection using YOLOv8 custom model."""
        results = self.model(roi_frame, verbose=False)
        drawer_open = False
        confidence = 0.0

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = self.model.names[cls]
                if label == "drawer_open" and conf >= self.threshold:
                    drawer_open = True
                    confidence = conf

        new_state = "open" if drawer_open else "closed"
        state_changed = new_state != self.prev_state
        if state_changed:
            self.state_change_ts = timestamp_ms
            logger.info(f"Drawer state changed: {self.prev_state} → {new_state} "
                        f"(conf={confidence:.2f})")
        self.prev_state = new_state

        return {
            "state": new_state,
            "confidence": confidence,
            "state_changed": state_changed,
            "change_timestamp_ms": self.state_change_ts,
        }

    def _detect_heuristic(self, roi_frame, timestamp_ms: float) -> dict:
        """Fallback: background subtraction + contour area analysis."""
        fg_mask = self._bg_subtractor.apply(roi_frame)
        _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        total_area = roi_frame.shape[0] * roi_frame.shape[1]
        motion_area = sum(cv2.contourArea(c) for c in contours)
        motion_ratio = motion_area / total_area if total_area > 0 else 0

        # Large sustained motion in drawer region → drawer opened
        drawer_open = motion_ratio > 0.15

        # Require a few consecutive frames to confirm state change
        if drawer_open:
            self._stable_frames += 1
        else:
            self._stable_frames = max(0, self._stable_frames - 1)

        confirmed_open = self._stable_frames >= 3
        new_state = "open" if confirmed_open else "closed"
        state_changed = new_state != self.prev_state

        if state_changed:
            self.state_change_ts = timestamp_ms
            logger.info(f"Drawer state changed (heuristic): {self.prev_state} → {new_state} "
                        f"(motion_ratio={motion_ratio:.3f})")
        self.prev_state = new_state

        return {
            "state": new_state,
            "confidence": min(motion_ratio * 3, 1.0),
            "state_changed": state_changed,
            "change_timestamp_ms": self.state_change_ts,
        }
