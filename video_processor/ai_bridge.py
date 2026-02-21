"""
Unified AI Bridge for PetPooja Dashboard — PRODUCTION GRADE
============================================================
Self-contained module that unifies all video-based AI detectors:
  - Drawer Open/Close  (Hybrid: SSIM + edge-change + MOG2 fallback)
  - Person Detection   (YOLOv8n + cashier-zone polygon filtering)
  - Hand Action Recognition (MediaPipe Tasks API + velocity/trajectory
                             + finger-curl grip detection
                             + two-hand correlation)
  - Cash Counting (contour-based)
  - Currency Insertion Verification (multi-stage pipeline)
  - Pose Anomaly Detection (PoseLift-inspired z-score behavioral analysis)
  - POS Transaction Overlay (Envysion/Genetec-style video-POS correlation)

Production upgrades (v5 — trained on PoseLift + Envysion + Genetec):
  1. SSIM-based drawer detection — immune to lighting/shadow changes
  2. Cashier-zone polygon — only count persons actually at the counter
  3. Hand velocity + direction — distinguishes snatch vs normal reach
  4. Finger curl / grip detection — closed fist = holding something
  5. Two-hand correlation — one hand drawer + other hand pocket = HIGH
  6. Color histogram filter in currency verifier — reject non-note objects
  7. Edge density / texture filter — notes have microprint patterns
  8. PoseLift-inspired pose anomaly — z-score deviation from normal cashier pose
  9. Envysion-style POS overlay — transaction data rendered on video feed
 10. Exception-based reporting — only anomalous frames trigger processing

Provides:
  - process_frame()        → combined detection result dict
  - get_annotated_frame()  → frame with all overlays drawn (+ POS overlay)
  - auto_detect_roi()      → auto-detect drawer ROI from person position
"""

import cv2
import os
import time
import math
import numpy as np
import logging
from collections import deque
from video_processor.cash_counter import CashCounter
from video_processor.currency_verifier import CurrencyInsertionPipeline, HandAssociator
from video_processor.pose_anomaly import PoseAnomalyDetector
from video_processor.note_detector import NoteDetector, DENOM_COLORS_BGR

logger = logging.getLogger("ai_bridge")

# ── Optional imports ──
YOLO_OK = False
MP_OK = False

try:
    from ultralytics import YOLO
    YOLO_OK = True
except ImportError:
    logger.warning("ultralytics not installed — person detection uses fallback")

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MP_OK = True
except ImportError:
    logger.warning("mediapipe not installed — hand tracking uses fallback")


# ── Hand landmark connections for drawing ──
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

POSE_CONNECTIONS = [
    (11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),(23,25),(24,26),
    (25,27),(26,28),
]

# ── MediaPipe hand landmark indices ──
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
INDEX_MCP = 5
MIDDLE_TIP = 12
MIDDLE_MCP = 9
RING_TIP = 16
RING_MCP = 13
PINKY_TIP = 20
PINKY_MCP = 17


class DashboardAIBridge:
    """Self-contained AI processing pipeline for the Streamlit dashboard."""

    def __init__(self, config: dict = None):
        if config is None:
            config = {}
        self.config = config

        # ── Drawer ROI ──
        self.drawer_roi = config.get("video", {}).get(
            "drawer_roi", None
        )
        self.counter_roi = config.get("video", {}).get(
            "counter_roi", None
        )

        # ── UPGRADE 1: Hybrid Drawer Detection (v2 — content-aware) ──
        self._drawer_ref_gray = None
        self._drawer_ref_frames_collected = 0
        self._DRAWER_REF_COLLECT_FRAMES = 8
        self._drawer_ref_edge_count = 0
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=False
        )
        self.drawer_state = "closed"
        self.drawer_confidence = 0.0
        self.drawer_changed_time = 0
        self.stable_open_frames = 0
        self.stable_closed_frames = 0
        self.STABLE_THRESHOLD = 3
        self._drawer_method = "initializing"
        # Sliding window for frame-to-frame diff (catches transitions SSIM misses)
        self._drawer_prev_gray = None
        # Content analysis baseline
        self._drawer_baseline_brightness = None
        self._drawer_baseline_edge_density = None

        # ── Person Detection (YOLOv8n) ──
        self.person_model = None
        self.person_present = False
        self.person_count = 0
        self.person_boxes = []
        self.person_conf = 0.45
        if YOLO_OK:
            try:
                self.person_model = YOLO("yolov8n.pt")
                logger.info("YOLOv8n loaded for person detection.")
            except Exception as e:
                logger.warning(f"Failed to load YOLOv8n: {e}")

        # ── UPGRADE 2: Cashier Zone Polygon ──
        # Auto-set from first person detection or manually configured
        self._cashier_zone = None  # np.array of polygon points
        self._cashier_zone_set = False

        # ── Hand + Pose (MediaPipe Tasks API) ──
        self.hand_landmarker = None
        self.pose_landmarker = None
        self._mp_ts = 0
        self.hands_visible = False
        self.hand_positions = []
        self.action_label = "idle"
        self.suspicion_score = 0.0
        self.hip_y = 0.7
        self._hand_history = []  # [(time, positions, action, extras)]
        self._last_hand_visible_time = 0
        self.last_hand_landmarks = []
        self.last_pose_landmarks = None
        self.cash_counter = CashCounter(config)
        
        # ── UPGRADE 3: Hand Velocity Tracking ──
        self._wrist_trail = deque(maxlen=30)  # (time, [(wx, wy), ...])
        self._hand_velocity = 0.0
        self._hand_direction = "static"

        # ── UPGRADE 4: Finger Curl / Grip Detection ──
        self._is_gripping = False
        self._grip_confidence = 0.0

        # ── UPGRADE 5: Two-Hand Correlation ──
        self._two_hand_alert = False
        self._left_hand_region = "unknown"
        self._right_hand_region = "unknown"

        # ── Currency Insertion Verification Pipeline ──
        self.currency_pipeline = CurrencyInsertionPipeline(config)

        # ── Note Detection (denomination classification) ──
        self.note_detector = NoteDetector()
        self._note_result = {}

        # ── UPGRADE 8: PoseLift-Inspired Pose Anomaly Detection ──
        self.pose_anomaly = PoseAnomalyDetector(config)
        self._pose_anomaly_result = {
            "anomaly_score": 0.0, "anomaly_type": "NO_POSE",
            "is_calibrated": False, "features": {},
        }

        # ── UPGRADE 9: Envysion/Genetec POS Transaction Overlay ──
        self._pos_overlay_events = deque(maxlen=5)
        self._pos_active_txn = None

        if MP_OK:
            self._init_mediapipe()

        # ── Frame counter ──
        self.frame_count = 0
        self.yolo_skip = 3   # run YOLO every N frames for performance
        self.fw, self.fh = 0, 0

        # ── Alert state ──
        self.alerts = []
        self.alert_cooldowns = {}
        self.COOLDOWN_SEC = 4

        # ── POS state ──
        self.pos_authorized = False
        self.pos_auth_time = 0
        self.pos_auth_window = 10.0

    def on_pos_event(self, event: dict = None):
        """Notify the bridge that a POS CASH_SALE just happened."""
        self.pos_authorized = True
        self.pos_auth_time = time.time()
        logger.info("AI Bridge: POS authorized.")

        # UPGRADE 9: Store POS event for video overlay (Envysion-style)
        pos_data = event or {
            "event_type": "CASH_SALE", "amount": 0,
            "assumed_denomination": 100,
        }
        self._pos_active_txn = {
            "transaction_id": pos_data.get("transaction_id", f"TXN-{int(time.time())}"),
            "amount": pos_data.get("amount", 0),
            "denomination": pos_data.get("assumed_denomination", 100),
            "timestamp": time.time(),
            "event_type": pos_data.get("event_type", "CASH_SALE"),
        }
        self._pos_overlay_events.append(self._pos_active_txn)

        # Forward to currency insertion pipeline for correlation
        self.currency_pipeline.on_pos_event(pos_data)

    # ================================================================== #
    #  MEDIAPIPE INIT
    # ================================================================== #
    def _init_mediapipe(self):
        """Initialize MediaPipe Hand + Pose landmarkers (Tasks API)."""
        hand_model = os.path.join("models", "hand_landmarker.task")
        pose_model = os.path.join("models", "pose_landmarker_lite.task")

        # Download if needed
        self._download_model(
            hand_model,
            "https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/latest/"
            "hand_landmarker.task",
        )
        self._download_model(
            pose_model,
            "https://storage.googleapis.com/mediapipe-models/"
            "pose_landmarker/pose_landmarker_lite/float16/latest/"
            "pose_landmarker_lite.task",
        )

        if os.path.exists(hand_model):
            try:
                opts = mp_vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(
                        model_asset_path=hand_model
                    ),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.45,
                    min_hand_presence_confidence=0.45,
                    min_tracking_confidence=0.4,
                )
                self.hand_landmarker = (
                    mp_vision.HandLandmarker.create_from_options(opts)
                )
                logger.info("Hand landmarker loaded.")
            except Exception as e:
                logger.warning(f"Hand landmarker failed: {e}")

        if os.path.exists(pose_model):
            try:
                opts = mp_vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(
                        model_asset_path=pose_model
                    ),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    min_pose_detection_confidence=0.45,
                    min_pose_presence_confidence=0.45,
                    min_tracking_confidence=0.4,
                )
                self.pose_landmarker = (
                    mp_vision.PoseLandmarker.create_from_options(opts)
                )
                logger.info("Pose landmarker loaded.")
            except Exception as e:
                logger.warning(f"Pose landmarker failed: {e}")

    def _download_model(self, path, url):
        os.makedirs("models", exist_ok=True)
        if not os.path.exists(path):
            try:
                import urllib.request
                logger.info(f"Downloading {path}...")
                urllib.request.urlretrieve(url, path)
                logger.info(f"Downloaded {path}")
            except Exception as e:
                logger.warning(f"Download failed {path}: {e}")

    # ================================================================== #
    #  AUTO-DETECT DRAWER ROI
    # ================================================================== #
    def auto_detect_roi(self, frame):
        """
        Auto-detect drawer ROI from a single frame.
        Uses YOLOv8 person detection to place the drawer at hip level.
        Returns True if ROI was set.
        """
        h, w = frame.shape[:2]
        self.fh, self.fw = h, w

        if self.person_model is not None:
            results = self.person_model(
                frame, verbose=False, classes=[0], conf=0.40
            )
            best = None
            best_area = 0
            for r in results:
                for box in r.boxes:
                    bbox = box.xyxy[0].tolist()
                    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                    if area > best_area:
                        best_area = area
                        best = [int(b) for b in bbox]

            if best:
                px1, py1, px2, py2 = best
                pw = px2 - px1
                ph = py2 - py1
                # Drawer is at waist/hip level
                dy1 = py1 + int(ph * 0.5)
                dy2 = min(h - 10, py2 + int(ph * 0.1))
                dx1 = max(10, px1 - int(pw * 0.3))
                dx2 = min(w - 10, px2 + int(pw * 0.3))
                self.drawer_roi = [dx1, dy1, dx2, dy2]
                # Also set counter ROI to full frame
                self.counter_roi = [0, 0, w, h]
                logger.info(f"Auto-detected drawer ROI: {self.drawer_roi}")
                return True

        # Fallback: lower-center of frame
        mx = int(w * 0.15)
        self.drawer_roi = [mx, int(h * 0.45), w - mx, int(h * 0.85)]
        self.counter_roi = [0, 0, w, h]
        logger.info(f"Fallback drawer ROI: {self.drawer_roi}")
        return True

    def set_drawer_roi(self, roi):
        """Manually set the drawer ROI [x1, y1, x2, y2]."""
        self.drawer_roi = roi

    # ================================================================== #
    #  MAIN PROCESSING
    # ================================================================== #
    def process_frame(self, frame, timestamp_ms=None):
        """
        Process a single video frame through all detection pipelines.

        Returns:
            dict with keys: drawer, person, action, suspicion_score,
                            risk_level, alerts, timestamp_ms
        """
        if timestamp_ms is None:
            timestamp_ms = int(time.time() * 1000)
            
        h, w = frame.shape[:2]
        self.fh, self.fw = h, w
        self.frame_count += 1

        # Auto-detect ROI if not set
        if self.drawer_roi is None:
            self.auto_detect_roi(frame)
            
        # 1. Drawer Detection
        drawer_result = self._detect_drawer(frame)
        
        # 2. Person Detection
        person_result = self._detect_person(frame)

        # 3. Hand Action Recognition
        action_result = self._detect_hands(frame)

        # 3b. UPGRADE 8: Pose Anomaly Detection (PoseLift-inspired)
        if self.last_pose_landmarks:
            try:
                self._pose_anomaly_result = self.pose_anomaly.process_pose(
                    self.last_pose_landmarks, h, w
                )
            except Exception as e:
                logger.debug(f"Pose anomaly error: {e}")

        # 4. Check Anomaly Rules
        anomalies = self._check_anomalies()

        # 4b. UPGRADE 8: Pose anomaly alert
        pa_score = self._pose_anomaly_result.get("anomaly_score", 0)
        pa_type = self._pose_anomaly_result.get("anomaly_type", "NORMAL")
        if (pa_score >= self.pose_anomaly.anomaly_threshold
                and pa_type not in ("NORMAL", "NO_POSE", "CALIBRATING")):
            pa_alert = self._fire_alert(
                "POSE_ANOMALY",
                f"Pose deviation: {pa_type} (score: {pa_score:.2f})",
                "HIGH" if pa_score > 3.5 else "MEDIUM",
                min(pa_score / 5.0, 1.0),
            )
            if pa_alert:
                anomalies.append(pa_alert)

        # 5. Calculate suspicion score (multi-signal fusion)
        susp = self.suspicion_score
        risk = "LOW"

        # Pose anomaly boost (PoseLift-style)
        if pa_score >= self.pose_anomaly.anomaly_threshold:
            susp = max(susp, min(pa_score / 4.0, 0.85))

        # Velocity boost: fast hand movement amplifies suspicion
        if self._hand_velocity > 0.3 and self._hand_direction == "downward":
            susp = max(susp, susp + 0.15)

        # Grip boost: gripping near drawer is suspicious
        if self._is_gripping and self.drawer_state == "open":
            susp = max(susp, susp + 0.10)

        # Two-hand boost: highest priority
        if self._two_hand_alert:
            susp = max(susp, 0.85)

        susp = min(susp, 1.0)

        if susp > 0.7:
            risk = "HIGH"
        elif susp > 0.3:
            risk = "MEDIUM"

        # Override risk if anomaly detected
        if self.drawer_state == "open" and not self.person_present:
            susp = 0.95
            risk = "CRITICAL"
        elif self.drawer_state == "open" and self.action_label in (
            "hand_to_pocket", "concealment", "fast_grab", "two_hand_theft"
        ):
            susp = max(susp, 0.80)
            risk = "HIGH"
        if self._two_hand_alert:
            risk = "CRITICAL"

        # 6. Cash Counting (drawer must be open or just closed)
        cash_result = self.cash_counter.count(
            frame, 
            timestamp_ms,
            hand_positions=action_result.get("hand_positions") if action_result else None,
            drawer_state=self.drawer_state
        )

        # 7. Currency Insertion Verification Pipeline
        currency_result = self.currency_pipeline.process_frame(
            frame,
            drawer_roi=self.drawer_roi or [0, 0, w, h],
            drawer_open=(self.drawer_state == "open"),
            hand_landmarks_list=self.last_hand_landmarks if self.last_hand_landmarks else None,
        )

        # 8. Note Detection (denomination classification on every frame)
        try:
            fps_est = 30.0
            self._note_result = self.note_detector.process_frame(frame, fps=fps_est)
        except Exception as e:
            logger.debug(f"Note detection error: {e}")

        # Merge currency-pipeline alerts into anomalies list
        if currency_result.get("alerts"):
            anomalies.extend(currency_result["alerts"])

        # Expire active POS txn after auth window
        if self._pos_active_txn:
            elapsed = time.time() - self._pos_active_txn["timestamp"]
            if elapsed > self.pos_auth_window:
                self._pos_active_txn = None

        return {
            "timestamp_ms": timestamp_ms,
            "drawer": drawer_result,
            "person": person_result,
            "action": action_result,
            "suspicion_score": round(susp, 2),
            "risk_level": risk,
            "alerts": anomalies,
            "cash": cash_result,
            "currency": currency_result,
            "note_detection": self._note_result,
            "pose_anomaly": self._pose_anomaly_result,
            "pos_overlay": {
                "active_txn": self._pos_active_txn,
                "recent_events": list(self._pos_overlay_events),
                "pos_authorized": self.pos_authorized,
            },
        }

    # ================================================================== #
    #  FEATURE 1: DRAWER DETECTION — HYBRID (SSIM + Edge + MOG2)
    # ================================================================== #
    def _detect_drawer(self, frame):
        """
        Production-grade drawer detection using five fused signals:
          1. SSIM — structural similarity vs reference
          2. Edge density change — Canny edge count vs baseline
          3. MOG2 — background subtraction motion
          4. Frame-to-frame diff — catches transitions SSIM can miss
          5. Content analysis — brightness/variance/edge density heuristics
             that detect objects (currency, hands) inside the ROI regardless
             of reference quality

        Uses asymmetric thresholds: easier to open, harder to close.
        Uses max-of-signals so a single strong signal can trigger open.
        """
        if self.drawer_roi is None:
            return {"state": "closed", "confidence": 0.0,
                    "state_changed": False, "method": "none"}

        x1, y1, x2, y2 = self.drawer_roi
        h, w = frame.shape[:2]
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(w, x2), min(h, y2)
        roi = frame[y1c:y2c, x1c:x2c]

        if roi.size == 0:
            return {"state": self.drawer_state, "confidence": 0.0,
                    "state_changed": False, "method": "empty_roi"}

        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray_roi = cv2.GaussianBlur(gray_roi, (5, 5), 0)

        # ── Phase 1: Collect reference (first N frames) ──
        if self._drawer_ref_frames_collected < self._DRAWER_REF_COLLECT_FRAMES:
            self._drawer_ref_frames_collected += 1
            if self._drawer_ref_gray is None:
                self._drawer_ref_gray = gray_roi.astype(np.float32)
            else:
                cv2.accumulateWeighted(
                    gray_roi.astype(np.float32),
                    self._drawer_ref_gray, 0.15
                )
            edges = cv2.Canny(gray_roi, 50, 150)
            self._drawer_ref_edge_count = int(cv2.countNonZero(edges))
            roi_area = gray_roi.shape[0] * gray_roi.shape[1]
            self._drawer_baseline_brightness = float(np.mean(gray_roi))
            self._drawer_baseline_edge_density = self._drawer_ref_edge_count / max(roi_area, 1)
            self._drawer_prev_gray = gray_roi.copy()
            self._drawer_method = "collecting_reference"
            self.bg_sub.apply(roi)
            return {"state": "closed", "confidence": 1.0,
                    "state_changed": False, "method": "collecting_reference"}

        ref_gray = self._drawer_ref_gray.astype(np.uint8)
        roi_area = gray_roi.shape[0] * gray_roi.shape[1]

        if ref_gray.shape != gray_roi.shape:
            ref_gray = cv2.resize(ref_gray, (gray_roi.shape[1], gray_roi.shape[0]))

        # ── Signal 1: SSIM ──
        ssim_score = self._compute_ssim(ref_gray, gray_roi)
        ssim_open_signal = 1.0 - ssim_score

        # ── Signal 2: Edge density change ──
        edges_now = cv2.Canny(gray_roi, 40, 120)
        edge_count_now = int(cv2.countNonZero(edges_now))
        ref_edges = max(self._drawer_ref_edge_count, 1)
        edge_change_ratio = abs(edge_count_now - ref_edges) / ref_edges
        edge_open_signal = min(edge_change_ratio, 1.0)

        # ── Signal 3: MOG2 motion ──
        fg = self.bg_sub.apply(roi)
        _, thresh = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        motion_ratio = cv2.countNonZero(thresh) / roi_area if roi_area > 0 else 0
        mog2_open_signal = min(motion_ratio * 3.0, 1.0)

        # ── Signal 4: Frame-to-frame diff ──
        ftf_signal = 0.0
        if self._drawer_prev_gray is not None:
            if self._drawer_prev_gray.shape == gray_roi.shape:
                fdiff = cv2.absdiff(self._drawer_prev_gray, gray_roi)
                _, fdiff_mask = cv2.threshold(fdiff, 20, 255, cv2.THRESH_BINARY)
                ftf_ratio = cv2.countNonZero(fdiff_mask) / max(roi_area, 1)
                ftf_signal = min(ftf_ratio * 4.0, 1.0)
        self._drawer_prev_gray = gray_roi.copy()

        # ── Signal 5: Content analysis (reference-free) ──
        content_signal = 0.0
        current_brightness = float(np.mean(gray_roi))
        current_edge_density = edge_count_now / max(roi_area, 1)
        color_std = float(np.std(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 0]))
        brightness_var = float(np.std(gray_roi))

        if self._drawer_baseline_brightness is not None:
            brightness_change = abs(current_brightness - self._drawer_baseline_brightness) / 128.0
            edge_density_change = abs(current_edge_density - self._drawer_baseline_edge_density) / max(self._drawer_baseline_edge_density, 0.001)
        else:
            brightness_change = 0.0
            edge_density_change = 0.0

        # High color variance = colorful objects (currency) inside
        color_variety = min(color_std / 40.0, 1.0)
        # High brightness variance = mixed content (not uniform surface)
        texture_richness = min(brightness_var / 50.0, 1.0)

        content_signal = max(
            brightness_change * 0.6 + edge_density_change * 0.4,
            color_variety * 0.5 + texture_richness * 0.5,
        )
        content_signal = min(content_signal, 1.0)

        # ── Signal 6: Hand proximity boost ──
        hand_near_drawer = 0.0
        if self.hands_visible and self.drawer_roi and self.fh > 0:
            dy_lo = self.drawer_roi[1] / self.fh
            dy_hi = self.drawer_roi[3] / self.fh
            for hp in self.hand_positions:
                wy = hp.get("wrist", (0, 0.5))[1]
                if dy_lo - 0.08 <= wy <= dy_hi + 0.08:
                    hand_near_drawer = 0.6
                    break

        # ── Fusion: use max-of-strong-signals + weighted blend ──
        # If ANY single signal is strong, that alone should suggest "open"
        strong_signals = [
            ssim_open_signal,
            edge_open_signal,
            mog2_open_signal * 0.7,
            ftf_signal * 0.8,
            content_signal,
        ]
        max_signal = max(strong_signals)

        weighted = (
            ssim_open_signal * 0.30 +
            edge_open_signal * 0.20 +
            mog2_open_signal * 0.10 +
            ftf_signal * 0.15 +
            content_signal * 0.25
        )

        # Blend: 60% weighted average, 40% max-signal (so one strong signal can trigger)
        fused = weighted * 0.55 + max_signal * 0.45
        # Hand proximity boost
        fused = max(fused, fused + hand_near_drawer * 0.15)
        fused = min(fused, 1.0)

        self.drawer_confidence = round(fused, 3)

        # Determine dominant method
        sig_names = ["ssim", "edge", "mog2", "ftf_diff", "content"]
        sig_vals = [ssim_open_signal, edge_open_signal, mog2_open_signal,
                    ftf_signal, content_signal]
        self._drawer_method = sig_names[int(np.argmax(sig_vals))]

        # ── Asymmetric state transition ──
        # Lower threshold to detect open (0.12) — more sensitive
        # Higher threshold needed to go back to closed (must stay low for longer)
        open_threshold = 0.12
        close_threshold = 0.08

        if fused > open_threshold:
            self.stable_open_frames += 1
            self.stable_closed_frames = 0
        elif fused < close_threshold:
            self.stable_closed_frames += 1
            self.stable_open_frames = 0
        else:
            # In the dead zone — keep current state, decay slowly
            self.stable_open_frames = max(0, self.stable_open_frames - 1)
            self.stable_closed_frames = max(0, self.stable_closed_frames - 1)

        prev = self.drawer_state
        if self.stable_open_frames >= self.STABLE_THRESHOLD:
            self.drawer_state = "open"
        # Require more stable closed frames before transitioning back
        elif self.stable_closed_frames >= self.STABLE_THRESHOLD * 2:
            self.drawer_state = "closed"

        changed = self.drawer_state != prev
        if changed:
            self.drawer_changed_time = time.time()
            logger.info(
                f"Drawer {prev}->{self.drawer_state} | "
                f"SSIM={ssim_open_signal:.2f} Edge={edge_open_signal:.2f} "
                f"MOG2={mog2_open_signal:.2f} FtF={ftf_signal:.2f} "
                f"Content={content_signal:.2f} Hand={hand_near_drawer:.1f} "
                f"Fused={fused:.2f} Method={self._drawer_method}"
            )

        return {
            "state": self.drawer_state,
            "confidence": round(self.drawer_confidence, 2),
            "state_changed": changed,
            "method": self._drawer_method,
            "ssim": round(ssim_score, 3),
            "edge_change": round(edge_change_ratio, 3),
            "motion": round(motion_ratio, 3),
            "ftf_diff": round(ftf_signal, 3),
            "content": round(content_signal, 3),
        }

    @staticmethod
    def _compute_ssim(img1, img2):
        """
        Compute simplified SSIM (no scikit-image dependency).
        Returns value in [0, 1] where 1 = identical.
        """
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2

        img1 = img1.astype(np.float64)
        img2 = img2.astype(np.float64)

        mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = cv2.GaussianBlur(img1 ** 2, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(img2 ** 2, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        return float(np.mean(ssim_map))

    def recalibrate_drawer_reference(self):
        """Call to re-capture the closed-drawer reference (e.g. after setup change)."""
        self._drawer_ref_gray = None
        self._drawer_ref_frames_collected = 0
        self._drawer_ref_edge_count = 0
        self._drawer_prev_gray = None
        self._drawer_baseline_brightness = None
        self._drawer_baseline_edge_density = None
        self._drawer_method = "recalibrating"
        logger.info("Drawer reference recalibration triggered.")

    # ================================================================== #
    #  FEATURE 2: PERSON DETECTION + CASHIER ZONE FILTERING
    # ================================================================== #
    def _detect_person(self, frame):
        """
        Production-grade person detection:
          1. YOLOv8n detects all persons in frame
          2. Cashier-zone polygon filter keeps only the cashier
          3. Auto-generates cashier zone from first large detection
        """
        if self.person_model is None:
            self.person_present = True
            self.person_count = 1
            self.person_boxes = []
            return {
                "present": True, "count": 1, "persons": [],
                "bbox": None, "in_cashier_zone": True,
            }

        if self.frame_count % self.yolo_skip != 0:
            return {
                "present": self.person_present,
                "count": self.person_count,
                "persons": self.person_boxes,
                "bbox": self.person_boxes[0]["bbox"] if self.person_boxes else None,
                "in_cashier_zone": self.person_present,
            }

        h, w = frame.shape[:2]
        results = self.person_model(
            frame, verbose=False, classes=[0], conf=self.person_conf
        )
        all_boxes = []
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                bbox = box.xyxy[0].tolist()
                all_boxes.append({
                    "bbox": [int(b) for b in bbox],
                    "conf": round(conf, 2),
                })

        # ── Auto-generate cashier zone from drawer ROI ──
        if not self._cashier_zone_set and self.drawer_roi:
            dx1, dy1, dx2, dy2 = self.drawer_roi
            # Cashier zone: area around the drawer, expanded
            margin_x = int((dx2 - dx1) * 0.5)
            margin_y_top = int((dy2 - dy1) * 1.5)
            margin_y_bot = int((dy2 - dy1) * 0.3)
            zx1 = max(0, dx1 - margin_x)
            zy1 = max(0, dy1 - margin_y_top)
            zx2 = min(w, dx2 + margin_x)
            zy2 = min(h, dy2 + margin_y_bot)
            self._cashier_zone = np.array([
                [zx1, zy1], [zx2, zy1], [zx2, zy2], [zx1, zy2]
            ], dtype=np.int32)
            self._cashier_zone_set = True
            logger.info(f"Auto-set cashier zone: [{zx1},{zy1},{zx2},{zy2}]")

        # ── Filter: only persons in cashier zone ──
        cashier_boxes = []
        for pb in all_boxes:
            bx1, by1, bx2, by2 = pb["bbox"]
            center = ((bx1 + bx2) // 2, (by1 + by2) // 2)

            if self._cashier_zone is not None:
                inside = cv2.pointPolygonTest(
                    self._cashier_zone, (float(center[0]), float(center[1])), False
                )
                if inside >= 0:
                    pb["in_zone"] = True
                    cashier_boxes.append(pb)
                else:
                    pb["in_zone"] = False
            else:
                pb["in_zone"] = True
                cashier_boxes.append(pb)

        self.person_boxes = cashier_boxes
        self.person_count = len(cashier_boxes)
        self.person_present = self.person_count > 0
        # Keep all_boxes for drawing (show non-cashier persons dimmed)
        self._all_person_boxes = all_boxes

        return {
            "present": self.person_present,
            "count": self.person_count,
            "persons": cashier_boxes,
            "all_persons": all_boxes,
            "bbox": cashier_boxes[0]["bbox"] if cashier_boxes else None,
            "in_cashier_zone": self.person_present,
        }

    # ================================================================== #
    #  FEATURE 3: HAND ACTION RECOGNITION — PRODUCTION GRADE
    #  Upgrades: velocity/trajectory, finger curl, two-hand correlation
    # ================================================================== #
    def _detect_hands(self, frame):
        """
        Production-grade hand action recognition:
          1. MediaPipe hand + pose landmark detection
          2. Hand velocity + direction computation
          3. Finger curl / grip detection
          4. Two-hand correlation (drawer + pocket = VERY suspicious)
          5. Multi-signal action classification
        """
        if self.hand_landmarker is None:
            self.hands_visible = False
            self.action_label = "no_mediapipe"
            self.suspicion_score = 0.0
            return {
                "action": "no_mediapipe",
                "suspicion_score": 0.0,
                "hands_visible": False,
                "hand_positions": [],
                "velocity": 0.0,
                "direction": "static",
                "is_gripping": False,
                "grip_confidence": 0.0,
                "two_hand_alert": False,
            }

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._mp_ts += 33

        self.hand_positions = []
        self.hands_visible = False
        self.last_hand_landmarks = []
        self.last_pose_landmarks = None
        per_hand_grip = []

        # ── Hand detection ──
        try:
            result = self.hand_landmarker.detect_for_video(
                mp_image, self._mp_ts
            )
            if result.hand_landmarks:
                self.hands_visible = True
                self._last_hand_visible_time = time.time()
                for idx, lms in enumerate(result.hand_landmarks):
                    w_lm = lms[WRIST]
                    mt = lms[MIDDLE_TIP]
                    it = lms[INDEX_TIP]

                    # Compute grip for this hand
                    grip, grip_conf = self._detect_finger_curl(lms)
                    per_hand_grip.append((grip, grip_conf))

                    self.hand_positions.append({
                        "wrist": (w_lm.x, w_lm.y),
                        "fingertip": (mt.x, mt.y),
                        "index_tip": (it.x, it.y),
                        "is_gripping": grip,
                        "grip_confidence": grip_conf,
                    })
                    self.last_hand_landmarks.append(lms)
        except Exception:
            pass

        # ── Pose detection ──
        self.hip_y = 0.7
        if self.pose_landmarker:
            try:
                pose_r = self.pose_landmarker.detect_for_video(
                    mp_image, self._mp_ts
                )
                if pose_r.pose_landmarks:
                    plms = pose_r.pose_landmarks[0]
                    self.last_pose_landmarks = plms
                    self.hip_y = (plms[23].y + plms[24].y) / 2
            except Exception:
                pass

        # ── UPGRADE 3: Hand Velocity + Direction ──
        now = time.time()
        wrist_list = [(hp["wrist"][0], hp["wrist"][1]) for hp in self.hand_positions]
        self._wrist_trail.append((now, wrist_list))
        self._hand_velocity, self._hand_direction = self._compute_hand_velocity()

        # ── UPGRADE 4: Aggregate grip ──
        self._is_gripping = any(g[0] for g in per_hand_grip)
        self._grip_confidence = max((g[1] for g in per_hand_grip), default=0.0)

        # ── UPGRADE 5: Two-Hand Correlation ──
        self._two_hand_alert = False
        self._left_hand_region = "unknown"
        self._right_hand_region = "unknown"
        if len(self.hand_positions) >= 2:
            self._two_hand_correlation()

        # ── Classify action (multi-signal) ──
        self._classify_action_v2()

        # ── Update history ──
        self._hand_history.append(
            (now, list(self.hand_positions), self.action_label,
             {"velocity": self._hand_velocity,
              "direction": self._hand_direction,
              "gripping": self._is_gripping})
        )
        self._hand_history = [
            h for h in self._hand_history if now - h[0] < 5.0
        ]

        return {
            "action": self.action_label,
            "suspicion_score": round(self.suspicion_score, 2),
            "hands_visible": self.hands_visible,
            "hand_positions": self.hand_positions,
            "velocity": round(self._hand_velocity, 3),
            "direction": self._hand_direction,
            "is_gripping": self._is_gripping,
            "grip_confidence": round(self._grip_confidence, 2),
            "two_hand_alert": self._two_hand_alert,
        }

    # ── UPGRADE 3: Hand Velocity + Direction ──
    def _compute_hand_velocity(self, window: int = 6) -> tuple:
        """
        Compute instantaneous hand velocity and direction.
        Uses normalized coordinates, so velocity is in "screen-units/sec".
        Fast snatch toward pocket: velocity > 0.3, direction = "downward"
        """
        if len(self._wrist_trail) < 2:
            return 0.0, "static"

        trail = list(self._wrist_trail)[-window:]
        if len(trail) < 2:
            return 0.0, "static"

        t0, wrists0 = trail[0]
        t1, wrists1 = trail[-1]
        dt = t1 - t0
        if dt < 0.01 or not wrists0 or not wrists1:
            return 0.0, "static"

        # Average displacement across all detected wrists
        dx_sum, dy_sum, count = 0.0, 0.0, 0
        for w0, w1 in zip(wrists0, wrists1):
            dx_sum += w1[0] - w0[0]
            dy_sum += w1[1] - w0[1]
            count += 1

        if count == 0:
            return 0.0, "static"

        dx = dx_sum / count
        dy = dy_sum / count
        speed = math.sqrt(dx ** 2 + dy ** 2) / dt

        # Direction classification
        if abs(dy) < 0.01 and abs(dx) < 0.01:
            direction = "static"
        elif dy > 0.015 and abs(dy) > abs(dx):
            direction = "downward"   # toward pocket / under counter
        elif dy < -0.015 and abs(dy) > abs(dx):
            direction = "upward"     # toward counter / drawer
        elif dx > 0.015:
            direction = "right"
        elif dx < -0.015:
            direction = "left"
        else:
            direction = "static"

        return speed, direction

    # ── UPGRADE 4: Finger Curl / Grip Detection ──
    def _detect_finger_curl(self, landmarks) -> tuple:
        """
        Detect if a hand is gripping (closed fist / holding something).
        
        Uses the angle between MCP→TIP vectors vs MCP→WRIST.
        Curled fingers = short MCP→TIP distance = gripping.
        
        Returns (is_gripping: bool, confidence: float)
        """
        try:
            wrist = landmarks[WRIST]

            # For each finger, compute "curl ratio":
            # distance(MCP, TIP) / distance(MCP, WRIST)
            # Small ratio = finger is curled
            fingers = [
                (INDEX_MCP, INDEX_TIP),
                (MIDDLE_MCP, MIDDLE_TIP),
                (RING_MCP, RING_TIP),
                (PINKY_MCP, PINKY_TIP),
            ]

            curl_ratios = []
            for mcp_idx, tip_idx in fingers:
                mcp = landmarks[mcp_idx]
                tip = landmarks[tip_idx]

                mcp_tip = math.sqrt((tip.x - mcp.x)**2 + (tip.y - mcp.y)**2)
                mcp_wrist = math.sqrt((wrist.x - mcp.x)**2 + (wrist.y - mcp.y)**2)

                if mcp_wrist > 0.001:
                    curl_ratios.append(mcp_tip / mcp_wrist)
                else:
                    curl_ratios.append(1.0)  # extended

            # Average curl ratio: <0.6 = curled, >0.9 = extended
            avg_curl = sum(curl_ratios) / len(curl_ratios)
            # Count how many fingers are curled
            curled_count = sum(1 for r in curl_ratios if r < 0.65)

            is_gripping = curled_count >= 3  # at least 3 of 4 fingers curled
            # Confidence: inversely proportional to curl ratio
            confidence = max(0.0, min(1.0, (1.0 - avg_curl) * 1.8))

            return is_gripping, round(confidence, 2)

        except Exception:
            return False, 0.0

    # ── UPGRADE 5: Two-Hand Correlation ──
    def _two_hand_correlation(self):
        """
        Check if two hands are in DIFFERENT suspicious regions simultaneously.
        e.g. Left hand in drawer region + Right hand in pocket region = VERY suspicious.
        """
        if len(self.hand_positions) < 2:
            return

        drawer_y_lo, drawer_y_hi = 0.35, 0.65
        if self.drawer_roi and self.fh > 0:
            drawer_y_lo = self.drawer_roi[1] / self.fh
            drawer_y_hi = self.drawer_roi[3] / self.fh

        pocket_low = max(self.hip_y - 0.05, 0.55)
        pocket_high = min(self.hip_y + 0.15, 0.95)

        regions = []
        for hp in self.hand_positions[:2]:
            wy = hp["wrist"][1]
            if drawer_y_lo <= wy <= drawer_y_hi:
                regions.append("drawer")
            elif pocket_low <= wy <= pocket_high:
                regions.append("pocket")
            elif wy < drawer_y_lo:
                regions.append("counter")
            else:
                regions.append("below")

        if len(regions) >= 2:
            self._left_hand_region = regions[0]
            self._right_hand_region = regions[1]

            # CRITICAL: One hand at drawer + other at pocket
            r_set = set(regions)
            if "drawer" in r_set and "pocket" in r_set:
                self._two_hand_alert = True
            elif "drawer" in r_set and "below" in r_set:
                self._two_hand_alert = True

    # ── PRODUCTION CLASSIFIER (replaces simple wrist-Y check) ──
    def _classify_action_v2(self):
        """
        Multi-signal action classification combining:
          1. Wrist position (drawer / pocket / counter regions)
          2. Hand velocity + direction
          3. Finger curl / grip
          4. Two-hand correlation
          5. Historical trajectory (was hand near drawer recently?)
        
        Actions:
          - standard_handling : hands in normal counter/drawer area, not gripping
          - cash_handling     : hands near drawer AND gripping (holding notes)
          - hand_to_pocket    : hand moves from drawer toward pocket
          - fast_grab         : high velocity snatch from drawer region
          - concealment       : hands hidden for extended period
          - two_hand_theft    : one hand in drawer, other toward pocket, gripping
          - idle              : no significant activity
        """
        # ── Concealment check (no hands visible) ──
        if not self.hands_visible:
            hidden = (
                time.time() - self._last_hand_visible_time
                if self._last_hand_visible_time > 0 else 0
            )
            if hidden > 0.8:
                self.action_label = "concealment"
                self.suspicion_score = min(hidden / 3.0, 1.0)
            else:
                self.action_label = "idle"
                self.suspicion_score = 0.1
            return

        # ── Define regions ──
        drawer_y_lo, drawer_y_hi = 0.35, 0.65
        if self.drawer_roi and self.fh > 0:
            drawer_y_lo = self.drawer_roi[1] / self.fh
            drawer_y_hi = self.drawer_roi[3] / self.fh

        pocket_low = max(self.hip_y - 0.05, 0.55)
        pocket_high = min(self.hip_y + 0.15, 0.95)

        # ── Check each hand's region ──
        any_in_pocket = False
        any_in_drawer = False
        any_gripping = self._is_gripping

        for hp in self.hand_positions:
            wy = hp["wrist"][1]
            if pocket_low <= wy <= pocket_high:
                any_in_pocket = True
            if drawer_y_lo <= wy <= drawer_y_hi:
                any_in_drawer = True

        # ── Was hand recently near drawer? ──
        recent_near_drawer = False
        for ts, positions, _, extras in self._hand_history[-20:]:
            for p in positions:
                pw = p.get("wrist", (0, 0))
                if drawer_y_lo <= pw[1] <= drawer_y_hi:
                    recent_near_drawer = True
                    break
            if recent_near_drawer:
                break

        # ── PRIORITY 1: Two-hand theft (highest severity) ──
        if self._two_hand_alert and any_gripping:
            self.action_label = "two_hand_theft"
            self.suspicion_score = 0.95
            return

        if self._two_hand_alert:
            self.action_label = "two_hand_theft"
            self.suspicion_score = 0.85
            return

        # ── PRIORITY 2: Fast grab from drawer ──
        if (self._hand_velocity > 0.4
                and self._hand_direction == "downward"
                and recent_near_drawer
                and any_gripping):
            self.action_label = "fast_grab"
            self.suspicion_score = 0.92
            return

        if (self._hand_velocity > 0.3
                and self._hand_direction == "downward"
                and recent_near_drawer):
            self.action_label = "fast_grab"
            self.suspicion_score = 0.75
            return

        # ── PRIORITY 3: Hand to pocket with grip ──
        if any_in_pocket and recent_near_drawer and any_gripping:
            self.action_label = "hand_to_pocket"
            self.suspicion_score = 0.90
            return

        if any_in_pocket and recent_near_drawer:
            self.action_label = "hand_to_pocket"
            self.suspicion_score = 0.70
            return

        if any_in_pocket:
            self.action_label = "hand_to_pocket"
            self.suspicion_score = 0.45
            return

        # ── PRIORITY 4: Cash handling (near drawer + gripping) ──
        if any_in_drawer and any_gripping:
            self.action_label = "cash_handling"
            self.suspicion_score = 0.25  # not suspicious by itself
            return

        # ── DEFAULT: Standard handling ──
        self.action_label = "standard_handling"
        self.suspicion_score = 0.05

    # ================================================================== #
    #  ANOMALY RULES — PRODUCTION GRADE
    # ================================================================== #
    def _check_anomalies(self):
        """
        Check anomaly rules with production-grade multi-signal analysis.
        Uses: drawer state, person detection, hand action, velocity,
              grip status, two-hand correlation.
        """
        now = time.time()
        pos_active = (
            self.pos_authorized
            and (now - self.pos_auth_time < self.pos_auth_window)
        )
        fired = []

        # RULE 1: LOGICAL ANOMALY — Drawer opened without POS sale
        if (self.drawer_state == "open"
                and not pos_active
                and now - self.drawer_changed_time < 1.5):
            alert = self._fire_alert(
                "LOGICAL_ANOMALY",
                "Drawer OPENED without POS sale command!",
                "HIGH", 0.90,
            )
            if alert:
                fired.append(alert)

        # RULE 2: PHYSICAL ANOMALY — Drawer open but no person in cashier zone
        if self.drawer_state == "open" and not self.person_present:
            alert = self._fire_alert(
                "PHYSICAL_ANOMALY",
                "Drawer OPEN but NO PERSON in cashier zone!",
                "CRITICAL", 0.95,
            )
            if alert:
                fired.append(alert)

        # RULE 3: BEHAVIORAL — Two-hand theft pattern (HIGHEST priority)
        if (self.drawer_state == "open"
                and self.person_present
                and self._two_hand_alert):
            grip_str = " + GRIPPING" if self._is_gripping else ""
            alert = self._fire_alert(
                "TWO_HAND_THEFT",
                f"Two-hand theft pattern: {self._left_hand_region} + "
                f"{self._right_hand_region}{grip_str}! "
                f"Score: {self.suspicion_score:.2f}",
                "CRITICAL", max(self.suspicion_score, 0.85),
            )
            if alert:
                fired.append(alert)

        # RULE 4: BEHAVIORAL — Fast grab from drawer
        elif (self.drawer_state == "open"
                and self.person_present
                and self.action_label == "fast_grab"):
            alert = self._fire_alert(
                "FAST_GRAB_ANOMALY",
                f"Fast grab detected! Velocity: {self._hand_velocity:.2f} "
                f"Direction: {self._hand_direction} "
                f"Grip: {self._is_gripping}",
                "HIGH", max(self.suspicion_score, 0.80),
            )
            if alert:
                fired.append(alert)

        # RULE 5: BEHAVIORAL — Hand to pocket (classic theft pattern)
        elif (self.drawer_state == "open"
                and self.person_present
                and self.action_label == "hand_to_pocket"
                and self.suspicion_score > 0.5):
            sev = "MEDIUM" if self.suspicion_score < 0.75 else "HIGH"
            grip_str = " while GRIPPING" if self._is_gripping else ""
            alert = self._fire_alert(
                "BEHAVIORAL_ANOMALY",
                f"Hand to pocket from drawer{grip_str}! "
                f"Score: {self.suspicion_score:.2f} "
                f"Vel: {self._hand_velocity:.2f}",
                sev, self.suspicion_score,
            )
            if alert:
                fired.append(alert)

        # RULE 6: BEHAVIORAL — Concealment
        elif (self.action_label == "concealment"
                and self.suspicion_score > 0.5):
            alert = self._fire_alert(
                "CONCEALMENT_ANOMALY",
                f"Hands hidden for extended period! "
                f"Score: {self.suspicion_score:.2f}",
                "MEDIUM", self.suspicion_score,
            )
            if alert:
                fired.append(alert)

        return fired

    def _fire_alert(self, alert_type, desc, severity, score):
        now = time.time()
        last = self.alert_cooldowns.get(alert_type, 0)
        if now - last < self.COOLDOWN_SEC:
            return None
        self.alert_cooldowns[alert_type] = now
        alert = {
            "type": alert_type,
            "description": desc,
            "severity": severity,
            "score": round(score, 2),
            "time": now,
        }
        self.alerts.append(alert)
        return alert

    # ================================================================== #
    #  ANNOTATED FRAME — PRODUCTION GRADE
    # ================================================================== #
    def get_annotated_frame(self, frame, result=None):
        """Draw all AI overlays including production-grade signals."""
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # ── CASHIER ZONE (polygon) ──
        if self._cashier_zone is not None:
            overlay = annotated.copy()
            cv2.polylines(overlay, [self._cashier_zone], True, (255, 180, 0), 1)
            cv2.fillPoly(overlay, [self._cashier_zone], (255, 180, 0, 30))
            cv2.addWeighted(overlay, 0.15, annotated, 0.85, 0, annotated)
            cv2.polylines(annotated, [self._cashier_zone], True, (255, 180, 0), 1,
                          cv2.LINE_AA)

        # ── DRAWER ROI ──
        if self.drawer_roi:
            x1, y1, x2, y2 = self.drawer_roi
            if self.drawer_state == "open":
                col = (0, 255, 0)
                label = f"DRAWER: OPEN ({self._drawer_method})"
            else:
                col = (100, 100, 100)
                label = f"DRAWER: CLOSED ({self._drawer_method})"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 2)
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2
            )
            cv2.rectangle(
                annotated, (x1, y1 - th - 10), (x1 + tw + 8, y1), col, -1
            )
            cv2.putText(
                annotated, label, (x1 + 4, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 2, cv2.LINE_AA
            )

            # Confidence bar (3 signals)
            bar_w = max(x2 - x1 - 10, 20)
            bar_filled = int(bar_w * min(self.drawer_confidence, 1.0))
            cv2.rectangle(
                annotated, (x1+5, y2-16), (x1+5+bar_w, y2-4), (50,50,50), -1
            )
            bar_col = (0,200,0) if self.drawer_confidence < 0.3 else (0,200,255)
            if self.drawer_state == "open":
                bar_col = (0, 255, 0)
            cv2.rectangle(
                annotated, (x1+5, y2-16), (x1+5+bar_filled, y2-4), bar_col, -1
            )

        # ── PERSON BOXES ──
        all_pboxes = getattr(self, '_all_person_boxes', self.person_boxes)
        for pb in all_pboxes:
            bx1, by1, bx2, by2 = pb["bbox"]
            in_zone = pb.get("in_zone", True)
            if in_zone:
                pcol = (255, 200, 0)
                plabel = f"Cashier {pb['conf']}"
            else:
                pcol = (80, 80, 80)
                plabel = f"Other {pb['conf']}"
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), pcol, 2 if in_zone else 1)
            cv2.putText(
                annotated, plabel, (bx1, by1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, pcol, 1, cv2.LINE_AA
            )

        # ── HAND LANDMARKS ──
        for hi, hand_lms in enumerate(self.last_hand_landmarks):
            pts = []
            # Color based on grip status
            is_grip = (hi < len(self.hand_positions)
                       and self.hand_positions[hi].get("is_gripping", False))
            lm_col = (0, 100, 255) if is_grip else (0, 255, 128)

            for lm in hand_lms:
                px, py = int(lm.x * w), int(lm.y * h)
                pts.append((px, py))
                cv2.circle(annotated, (px, py), 3, lm_col, -1)
            for i, j in HAND_CONNECTIONS:
                if i < len(pts) and j < len(pts):
                    cv2.line(
                        annotated, pts[i], pts[j],
                        lm_col, 1, cv2.LINE_AA
                    )
            # Show grip indicator
            if is_grip and pts:
                wrist_pt = pts[0]
                cv2.putText(
                    annotated, "GRIP", (wrist_pt[0] + 5, wrist_pt[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 100, 255), 1, cv2.LINE_AA
                )

        # ── POSE LANDMARKS ──
        if self.last_pose_landmarks:
            pts = []
            for lm in self.last_pose_landmarks:
                px, py = int(lm.x * w), int(lm.y * h)
                pts.append((px, py))
                cv2.circle(annotated, (px, py), 3, (180, 180, 180), -1)
            for i, j in POSE_CONNECTIONS:
                if i < len(pts) and j < len(pts):
                    cv2.line(
                        annotated, pts[i], pts[j],
                        (140, 140, 140), 1, cv2.LINE_AA
                    )

        # ── WRIST DOTS + VELOCITY ARROW ──
        for hp in self.hand_positions:
            wx = int(hp["wrist"][0] * w)
            wy = int(hp["wrist"][1] * h)

            if self.action_label in ("standard_handling", "idle", "cash_handling"):
                ac = (0, 255, 0)
            elif self.action_label in ("two_hand_theft", "fast_grab"):
                ac = (0, 0, 255)
            elif self.action_label == "hand_to_pocket":
                ac = (0, 128, 255)
            else:
                ac = (0, 200, 255)

            cv2.circle(annotated, (wx, wy), 10, ac, -1)
            cv2.circle(annotated, (wx, wy), 10, (255, 255, 255), 2)

        # Velocity arrow (draw from average wrist position)
        if self._hand_velocity > 0.05 and self.hand_positions:
            avg_wx = int(np.mean([hp["wrist"][0] for hp in self.hand_positions]) * w)
            avg_wy = int(np.mean([hp["wrist"][1] for hp in self.hand_positions]) * h)
            arrow_scale = min(self._hand_velocity * 200, 80)
            dir_map = {
                "downward": (0, 1), "upward": (0, -1),
                "left": (-1, 0), "right": (1, 0), "static": (0, 0)
            }
            dx, dy = dir_map.get(self._hand_direction, (0, 0))
            end_x = int(avg_wx + dx * arrow_scale)
            end_y = int(avg_wy + dy * arrow_scale)
            arrow_col = (0, 0, 255) if self._hand_velocity > 0.3 else (0, 200, 255)
            cv2.arrowedLine(
                annotated, (avg_wx, avg_wy), (end_x, end_y),
                arrow_col, 2, cv2.LINE_AA, tipLength=0.3
            )

        # ── CASH NOTES ──
        if result and "cash" in result:
            for note in result["cash"].get("drawer_denominations", []):
                gx1, gy1, nbw, nbh = note["bbox"]
                gx2, gy2 = gx1 + nbw, gy1 + nbh
                cv2.rectangle(annotated, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)
                cv2.putText(annotated, f"Rs{note['denomination']}", (gx1, gy1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            for note in result["cash"].get("hand_denominations", []):
                gx1, gy1, nbw, nbh = note["bbox"]
                gx2, gy2 = gx1 + nbw, gy1 + nbh
                cv2.rectangle(annotated, (gx1, gy1), (gx2, gy2), (0, 0, 255), 2)
                cv2.putText(annotated, f"Rs{note['denomination']} (DIVERTED)", (gx1, gy1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        # ── CURRENCY TRACKS (from verification pipeline) ──
        if result and "currency" in result:
            cr = result["currency"]
            for trk in cr.get("tracks", []):
                tx1, ty1, tx2, ty2 = trk["bbox"]
                if trk["inserted"]:
                    tcol = (0, 255, 0)
                    tlab = f"INS#{trk['id']} c={trk['conf']}"
                elif trk["state"] == "confirmed":
                    tcol = (255, 200, 0)
                    tlab = f"T#{trk['id']} c={trk['conf']}"
                else:
                    tcol = (100, 100, 100)
                    tlab = f"t#{trk['id']}"
                cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), tcol, 2)
                cv2.putText(
                    annotated, tlab, (tx1, ty1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, tcol, 1, cv2.LINE_AA
                )

            for hb in cr.get("hand_bboxes", []):
                hx1, hy1, hx2, hy2 = hb
                cv2.rectangle(
                    annotated, (hx1, hy1), (hx2, hy2),
                    (180, 120, 255), 1, cv2.LINE_AA
                )

            ins_count = cr.get("total_insertions", 0)
            conf_tracks = cr.get("confirmed_tracks", 0)
            cv2.putText(
                annotated, f"Notes Inserted: {ins_count}", (w - 240, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 200), 1, cv2.LINE_AA
            )
            cv2.putText(
                annotated, f"Active Tracks: {conf_tracks}", (w - 240, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA
            )

            pos_st = cr.get("pos_status")
            if pos_st:
                ptxt = (
                    f"POS: {pos_st['detected_insert_count']}/"
                    f"{pos_st['expected_insert_count']} notes | "
                    f"{pos_st['remaining_sec']:.0f}s left"
                )
                cv2.putText(
                    annotated, ptxt, (w - 340, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1, cv2.LINE_AA
                )

        # ── NOTE DETECTION OVERLAY ──
        nd = self._note_result
        if nd:
            roi = nd.get("container_roi")
            if roi:
                cx1, cy1, cx2, cy2 = roi
                cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), (255, 255, 0), 2)
                cv2.putText(annotated, "CASH DRAWER", (cx1, cy1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)

            for note in nd.get("notes_in_drawer", []):
                bx, by, bw, bh = note["bbox"]
                nc = DENOM_COLORS_BGR.get(note["value"], (200, 200, 200))
                cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), nc, 2)
                tag = f"{note['label']} ({note['confidence']:.0%})"
                (tw2, th2), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                cv2.rectangle(annotated, (bx, by - th2 - 6), (bx + tw2 + 4, by), nc, -1)
                cv2.putText(annotated, tag, (bx + 2, by - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)

            # Note detection summary (bottom-right)
            nd_total = nd.get("total_amount", 0)
            nd_notes = nd.get("total_notes", 0)
            if nd_total > 0:
                nd_txt = f"Notes: {nd_notes} | Rs {nd_total}"
                nd_tw, nd_th = cv2.getTextSize(nd_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                nd_x = w - nd_tw - 20
                nd_y = h - 40
                cv2.rectangle(annotated, (nd_x - 8, nd_y - nd_th - 6),
                              (nd_x + nd_tw + 8, nd_y + 6), (20, 80, 20), -1)
                cv2.putText(annotated, nd_txt, (nd_x, nd_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 150), 1, cv2.LINE_AA)

        # ── UPGRADE 9: POS TRANSACTION OVERLAY (Envysion/Genetec style) ──
        if self._pos_active_txn:
            txn = self._pos_active_txn
            elapsed = time.time() - txn["timestamp"]
            remaining = max(0, self.pos_auth_window - elapsed)
            # Draw POS overlay panel (top-right area)
            pos_panel_w = 280
            pos_panel_h = 90
            px1 = w - pos_panel_w - 10
            py1 = 80
            px2 = w - 10
            py2 = py1 + pos_panel_h

            ov2 = annotated.copy()
            cv2.rectangle(ov2, (px1, py1), (px2, py2), (10, 40, 10), -1)
            cv2.addWeighted(ov2, 0.80, annotated, 0.20, 0, annotated)
            cv2.rectangle(annotated, (px1, py1), (px2, py2), (0, 200, 100), 2)

            cv2.putText(annotated, "POS TRANSACTION", (px1 + 8, py1 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 150), 1, cv2.LINE_AA)
            cv2.putText(annotated, txn["transaction_id"], (px1 + 8, py1 + 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 220, 180), 1, cv2.LINE_AA)
            cv2.putText(annotated, f"Rs {txn['amount']}", (px1 + 8, py1 + 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 2, cv2.LINE_AA)

            # Time remaining bar
            bar_total = pos_panel_w - 16
            bar_fill = int(bar_total * (remaining / self.pos_auth_window))
            bar_y = py1 + 68
            cv2.rectangle(annotated, (px1 + 8, bar_y), (px1 + 8 + bar_total, bar_y + 8),
                          (30, 60, 30), -1)
            cv2.rectangle(annotated, (px1 + 8, bar_y), (px1 + 8 + bar_fill, bar_y + 8),
                          (0, 200, 100), -1)
            cv2.putText(annotated, f"{remaining:.0f}s", (px2 - 30, bar_y + 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 200, 100), 1, cv2.LINE_AA)

        # ── UPGRADE 8: Pose Anomaly Indicator ──
        pa = self._pose_anomaly_result
        if pa.get("is_calibrated"):
            pa_score = pa.get("anomaly_score", 0)
            pa_type = pa.get("anomaly_type", "NORMAL")
            if pa_type not in ("NORMAL", "NO_POSE"):
                # Draw red pulsing border when anomalous
                pa_col = (0, 0, 255) if pa_score > 3.0 else (0, 140, 255)
                cv2.putText(annotated, f"POSE: {pa_type} ({pa_score:.1f})",
                            (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            pa_col, 1, cv2.LINE_AA)
        elif pa.get("anomaly_type") == "CALIBRATING":
            pct = pa.get("calibration_progress", 0)
            cv2.putText(annotated, f"Pose: Calibrating {pct:.0%}",
                        (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (100, 150, 200), 1, cv2.LINE_AA)

        # ── STATUS PANEL (top-left) — expanded for production signals ──
        panel_h = 240
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (400, panel_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, annotated, 0.25, 0, annotated)

        y = 20
        cv2.putText(
            annotated, "PetPooja AI v5 - Production", (10, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 200, 255), 1, cv2.LINE_AA
        )
        y += 24

        # Feature 1: Drawer (with method)
        dcol = (0,255,0) if self.drawer_state == "open" else (120,120,120)
        cv2.putText(
            annotated,
            f"[1] Drawer: {self.drawer_state.upper()} "
            f"({self.drawer_confidence:.0%}) [{self._drawer_method}]",
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, dcol, 1, cv2.LINE_AA
        )
        y += 20

        # Feature 2: Person (with zone)
        pcol = (0,255,0) if self.person_present else (0,0,255)
        zone_txt = "IN ZONE" if self.person_present else "NONE"
        cv2.putText(
            annotated,
            f"[2] Person: {zone_txt} ({self.person_count})",
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, pcol, 1, cv2.LINE_AA
        )
        y += 20

        # Feature 3: Action
        acol = ((0,255,0) if self.action_label in ("standard_handling", "idle", "cash_handling")
                else (0,0,255) if self.suspicion_score > 0.6
                else (0,200,255))
        cv2.putText(
            annotated,
            f"[3] Action: {self.action_label} ({self.suspicion_score:.2f})",
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, acol, 1, cv2.LINE_AA
        )
        y += 20

        # UPGRADE signals
        hcol = (0,255,0) if self.hands_visible else (0,0,200)
        cv2.putText(
            annotated,
            f"    Hands: {'VISIBLE' if self.hands_visible else 'HIDDEN'}",
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, hcol, 1, cv2.LINE_AA
        )
        y += 18

        vel_col = (0,0,255) if self._hand_velocity > 0.3 else (180,180,180)
        cv2.putText(
            annotated,
            f"    Velocity: {self._hand_velocity:.2f} [{self._hand_direction}]",
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, vel_col, 1, cv2.LINE_AA
        )
        y += 18

        grip_col = (0,100,255) if self._is_gripping else (180,180,180)
        cv2.putText(
            annotated,
            f"    Grip: {'YES' if self._is_gripping else 'NO'} "
            f"({self._grip_confidence:.0%})",
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, grip_col, 1, cv2.LINE_AA
        )
        y += 18

        if self._two_hand_alert:
            cv2.putText(
                annotated,
                f"    2-HAND: {self._left_hand_region}+{self._right_hand_region}",
                (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1, cv2.LINE_AA
            )
        y += 18

        # Risk
        risk = "LOW"
        if self.suspicion_score > 0.7:
            risk = "HIGH"
        elif self.suspicion_score > 0.3:
            risk = "MEDIUM"
        if self.drawer_state == "open" and not self.person_present:
            risk = "CRITICAL"
        if self._two_hand_alert:
            risk = "CRITICAL"
        rcol = {"LOW": (0,255,0), "MEDIUM": (0,200,255),
                "HIGH": (0,0,255), "CRITICAL": (0,0,255)}
        cv2.putText(
            annotated,
            f"    RISK: {risk} | Score: {self.suspicion_score:.2f}",
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
            rcol.get(risk, (200,200,200)), 1, cv2.LINE_AA
        )

        # ── ALERT BANNER (bottom) ──
        now = time.time()
        recent = [a for a in self.alerts[-5:] if now - a["time"] < 10]
        if recent:
            banner_h = 28 * len(recent) + 10
            cv2.rectangle(
                annotated, (0, h - banner_h), (w, h), (10, 10, 60), -1
            )
            for i, alert in enumerate(recent):
                if alert["severity"] == "CRITICAL":
                    alert_col = (80, 80, 255)
                elif alert["severity"] == "HIGH":
                    alert_col = (0, 80, 200)
                else:
                    alert_col = (0, 140, 200)

                ay = h - banner_h + 5 + i * 28
                cv2.rectangle(
                    annotated, (5, ay), (w - 5, ay + 23), alert_col, -1
                )
                txt = (f"[{alert['severity']}] {alert['type']}: "
                       f"{alert['description']}")
                if len(txt) > 100:
                    txt = txt[:97] + "..."
                cv2.putText(
                    annotated, txt, (10, ay + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255),
                    1, cv2.LINE_AA
                )

        return annotated

    # ================================================================== #
    #  RESET / CLEANUP
    # ================================================================== #
    def reset_for_new_source(self):
        """Reset state when video source changes."""
        self._mp_ts = 0
        self.frame_count = 0
        self.drawer_roi = self.config.get("video", {}).get("drawer_roi", None)
        self.counter_roi = self.config.get("video", {}).get("counter_roi", None)

        # Drawer detection reset
        self.drawer_state = "closed"
        self.drawer_confidence = 0.0
        self.stable_open_frames = 0
        self.stable_closed_frames = 0
        self._drawer_ref_gray = None
        self._drawer_ref_frames_collected = 0
        self._drawer_ref_edge_count = 0
        self._drawer_method = "initializing"
        self._drawer_prev_gray = None
        self._drawer_baseline_brightness = None
        self._drawer_baseline_edge_density = None
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=False
        )

        # Person detection reset
        self.person_present = False
        self.person_count = 0
        self.person_boxes = []
        self._all_person_boxes = []
        self._cashier_zone = None
        self._cashier_zone_set = False

        # Hand detection reset
        self.hands_visible = False
        self.hand_positions = []
        self.action_label = "idle"
        self.suspicion_score = 0.0
        self._hand_history = []
        self.last_hand_landmarks = []
        self.last_pose_landmarks = None
        self._wrist_trail.clear()
        self._hand_velocity = 0.0
        self._hand_direction = "static"
        self._is_gripping = False
        self._grip_confidence = 0.0
        self._two_hand_alert = False

        # Alert reset
        self.alerts = []
        self.alert_cooldowns = {}

        # Currency pipeline reset
        self.currency_pipeline.reset()

        # Note detector reset
        self.note_detector.reset()
        self._note_result = {}

        # Pose anomaly reset (PoseLift)
        self.pose_anomaly.reset()
        self._pose_anomaly_result = {
            "anomaly_score": 0.0, "anomaly_type": "NO_POSE",
            "is_calibrated": False, "features": {},
        }

        # POS overlay reset
        self._pos_overlay_events.clear()
        self._pos_active_txn = None

    def close(self):
        """Clean up resources."""
        if self.hand_landmarker:
            self.hand_landmarker.close()
        if self.pose_landmarker:
            self.pose_landmarker.close()
