"""
PetPooja — Live Demo: 3 Core Theft Detection Features
======================================================
Demonstrates the first 3 anomaly detection features with REAL accuracy:

  Feature 1: DRAWER OPEN/CLOSE DETECTION
  Feature 2: PERSON DETECTION (YOLOv8)
  Feature 3: HAND ACTION RECOGNITION (MediaPipe Tasks API)

  ANOMALY ALERTS:
    1. LOGICAL ANOMALY   — Drawer opens but no POS sale
    2. PHYSICAL ANOMALY  — Drawer opens while station is unattended
    3. BEHAVIORAL ANOMALY— Suspicious hand-to-pocket during drawer open

Usage:
    python live_demo.py                        # webcam
    python live_demo.py "path/to/video.mp4"    # video file

Controls:
    STEP 1: Click & drag to draw DRAWER ROI, press ENTER
    STEP 2: Watch live detection
      p = Simulate POS CASH_SALE (marks drawer access as "authorized")
      d = Toggle drawer state manually
      r = Reset alerts
      q = Quit
"""

import cv2
import numpy as np
import time
import sys
import os

# ── Try imports ──
YOLO_OK = False
MP_OK = False

try:
    from ultralytics import YOLO
    YOLO_OK = True
except ImportError:
    print("[WARN] ultralytics not installed -- person detection uses fallback")

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MP_OK = True
except ImportError:
    print("[WARN] mediapipe not installed -- hand tracking uses fallback")


# ── Hand landmark indices (MediaPipe Tasks) ──
WRIST = 0
INDEX_FINGER_TIP = 8
MIDDLE_FINGER_TIP = 12


def _draw_hand_landmarks(frame, landmarks, w, h):
    """Draw hand landmarks and connections on frame."""
    CONNECTIONS = [
        (0,1),(1,2),(2,3),(3,4),   # thumb
        (0,5),(5,6),(6,7),(7,8),   # index
        (0,9),(9,10),(10,11),(11,12),   # middle
        (0,13),(13,14),(14,15),(15,16), # ring
        (0,17),(17,18),(18,19),(19,20), # pinky
        (5,9),(9,13),(13,17),          # palm
    ]
    pts = []
    for lm in landmarks:
        px, py = int(lm.x * w), int(lm.y * h)
        pts.append((px, py))
        cv2.circle(frame, (px, py), 3, (0, 255, 128), -1)

    for i, j in CONNECTIONS:
        if i < len(pts) and j < len(pts):
            cv2.line(frame, pts[i], pts[j], (0, 200, 100), 1, cv2.LINE_AA)


def _draw_pose_landmarks(frame, landmarks, w, h):
    """Draw pose landmarks on frame."""
    POSE_CONNECTIONS = [
        (11,12),(11,13),(13,15),(12,14),(14,16),  # arms
        (11,23),(12,24),(23,24),(23,25),(24,26),   # torso + legs
        (25,27),(26,28),
    ]
    pts = []
    for lm in landmarks:
        px, py = int(lm.x * w), int(lm.y * h)
        pts.append((px, py))
        cv2.circle(frame, (px, py), 3, (180, 180, 180), -1)

    for i, j in POSE_CONNECTIONS:
        if i < len(pts) and j < len(pts):
            cv2.line(frame, pts[i], pts[j], (140, 140, 140), 1, cv2.LINE_AA)


class LiveDemo:
    """Full demo of 3 core theft-detection features."""

    def __init__(self, video_source=0):
        self.video_source = video_source

        # ── ROI ──
        self.drawer_roi = None
        self.drawing = False
        self.ix, self.iy = 0, 0
        self.fw, self.fh = 0, 0

        # ── Feature 1: Drawer Detection ──
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=False
        )
        self.drawer_state = "closed"
        self.drawer_confidence = 0.0
        self.drawer_changed_time = 0
        self.stable_open_frames = 0
        self.stable_closed_frames = 0
        self.STABLE_THRESHOLD = 5

        # ── Feature 2: Person Detection (YOLOv8) ──
        self.person_model = None
        self.person_present = False
        self.person_count = 0
        self.person_boxes = []
        self.person_conf_threshold = 0.45
        if YOLO_OK:
            print("[INFO] Loading YOLOv8n model for person detection...")
            self.person_model = YOLO("yolov8n.pt")
            print("[OK] YOLOv8n loaded.")

        # ── Feature 3: Hand + Pose (MediaPipe Tasks API) ──
        self.hand_landmarker = None
        self.pose_landmarker = None
        self.hand_positions = []
        self.hands_visible = False
        self.action_label = "idle"
        self.suspicion_score = 0.0
        self.hip_y = 0.7
        self.hand_history = []
        self.last_hand_visible_time = 0
        self.last_hand_landmarks = []    # raw landmark lists per hand
        self.last_pose_landmarks = None  # raw pose landmarks

        if MP_OK:
            print("[INFO] Loading MediaPipe Hand + Pose landmarkers...")
            hand_model = os.path.join("models", "hand_landmarker.task")
            pose_model = os.path.join("models", "pose_landmarker_lite.task")

            if os.path.exists(hand_model):
                hand_opts = mp_vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=hand_model),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.45,
                    min_hand_presence_confidence=0.45,
                    min_tracking_confidence=0.4,
                )
                self.hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_opts)
                print("[OK] Hand landmarker loaded.")
            else:
                print(f"[WARN] Hand model not found at {hand_model}")

            if os.path.exists(pose_model):
                pose_opts = mp_vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=pose_model),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    min_pose_detection_confidence=0.45,
                    min_pose_presence_confidence=0.45,
                    min_tracking_confidence=0.4,
                )
                self.pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_opts)
                print("[OK] Pose landmarker loaded.")
            else:
                print(f"[WARN] Pose model not found at {pose_model}")

        # ── POS State ──
        self.pos_authorized = False
        self.pos_auth_time = 0
        self.pos_auth_window = 5.0

        # ── Alert State ──
        self.alerts = []
        self.alert_cooldowns = {}
        self.COOLDOWN_SEC = 4

        # ── Frame counter + timestamp for MediaPipe ──
        self.frame_count = 0
        self.yolo_skip = 3
        self.mp_timestamp_ms = 0

    # ──────────────────────────────────────────
    # MOUSE CALLBACK
    # ──────────────────────────────────────────
    def _mouse_cb(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.ix, self.iy = x, y
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            param["temp_roi"] = [min(self.ix, x), min(self.iy, y),
                                  max(self.ix, x), max(self.iy, y)]
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            x1, y1 = min(self.ix, x), min(self.iy, y)
            x2, y2 = max(self.ix, x), max(self.iy, y)
            if (x2 - x1) > 30 and (y2 - y1) > 30:
                self.drawer_roi = [x1, y1, x2, y2]
                param["temp_roi"] = None

    # ──────────────────────────────────────────
    # AUTO-DETECT DRAWER from person position
    # ──────────────────────────────────────────
    def auto_detect_drawer(self, cap):
        """
        Automatically detect cash drawer location:
          1. Use YOLOv8 to find the cashier (person)
          2. Cash drawer is typically at hip/waist level, in front of them
          3. Place ROI at the person's lower-body region (where drawer sits)
          4. Fallback: use lower-center portion of the frame
        """
        print("\n  [AUTO] Scanning for cash drawer location...")

        best_person = None
        scan_frames = 0
        max_scan = 60  # scan up to 60 frames (~2 seconds)

        while scan_frames < max_scan:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            self.fh, self.fw = frame.shape[:2]
            scan_frames += 1

            if self.person_model and scan_frames % 3 == 0:
                results = self.person_model(frame, verbose=False, classes=[0],
                                             conf=0.40)
                for r in results:
                    for box in r.boxes:
                        conf = float(box.conf[0])
                        bbox = box.xyxy[0].tolist()
                        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                        if best_person is None or area > best_person["area"]:
                            best_person = {
                                "bbox": [int(b) for b in bbox],
                                "conf": conf,
                                "area": area,
                            }

        if best_person:
            # Person found! Place drawer ROI at their lower body
            px1, py1, px2, py2 = best_person["bbox"]
            person_w = px2 - px1
            person_h = py2 - py1

            # Drawer is at waist/hip level = bottom 40% of person bbox,
            # horizontally centered but wider (drawer extends beyond person)
            drawer_y1 = py1 + int(person_h * 0.5)
            drawer_y2 = min(self.fh - 10, py2 + int(person_h * 0.1))
            drawer_x1 = max(10, px1 - int(person_w * 0.3))
            drawer_x2 = min(self.fw - 10, px2 + int(person_w * 0.3))

            self.drawer_roi = [drawer_x1, drawer_y1, drawer_x2, drawer_y2]
            print(f"  [AUTO] Person detected at [{px1},{py1},{px2},{py2}] conf={best_person['conf']:.2f}")
            print(f"  [AUTO] Drawer ROI auto-set: {self.drawer_roi}")
            return True
        else:
            # Fallback: lower-center 40% of frame
            margin_x = int(self.fw * 0.15)
            self.drawer_roi = [
                margin_x,
                int(self.fh * 0.45),
                self.fw - margin_x,
                int(self.fh * 0.85),
            ]
            print(f"  [AUTO] No person found, using default ROI: {self.drawer_roi}")
            return True

    # ──────────────────────────────────────────
    # STEP 1: ROI Selection (manual OR auto)
    # ──────────────────────────────────────────
    def select_roi(self, cap, auto=False):
        """
        Select drawer ROI. If auto=True, uses auto-detection.
        Otherwise shows manual selection UI.
        Press 'a' during manual selection to trigger auto-detect.
        """
        if auto:
            return self.auto_detect_drawer(cap)

        print("\n" + "=" * 60)
        print("  STEP 1: Draw the DRAWER area (click & drag)")
        print("  Press ENTER to confirm | 'a' = AUTO-DETECT | ESC = quit")
        print("=" * 60)

        win = "PetPooja Demo - Select Drawer ROI"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cb_data = {"temp_roi": None}
        cv2.setMouseCallback(win, self._mouse_cb, cb_data)

        while True:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            self.fh, self.fw = frame.shape[:2]
            display = frame.copy()

            cv2.rectangle(display, (0, 0), (self.fw, 55), (30, 30, 30), -1)
            cv2.putText(display, "DRAW rectangle around DRAWER area, then press ENTER",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 200, 255), 1, cv2.LINE_AA)
            cv2.putText(display, "Press 'a' = AUTO-DETECT drawer  |  ESC = quit",
                        (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 255, 150), 1, cv2.LINE_AA)

            if cb_data["temp_roi"]:
                r = cb_data["temp_roi"]
                cv2.rectangle(display, (r[0], r[1]), (r[2], r[3]), (0, 255, 255), 2)

            if self.drawer_roi:
                x1, y1, x2, y2 = self.drawer_roi
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(display, "DRAWER ROI (press ENTER)", (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow(win, display)
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                return False
            elif key == ord('a'):
                # Auto-detect
                cv2.destroyWindow(win)
                cap_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
                result = self.auto_detect_drawer(cap)
                # Reset video position
                if isinstance(self.video_source, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return result
            elif key == 13 and self.drawer_roi:
                cv2.destroyWindow(win)
                return True

    # ──────────────────────────────────────────
    # FEATURE 1: Drawer State Detection
    # ──────────────────────────────────────────
    def detect_drawer(self, frame):
        x1, y1, x2, y2 = self.drawer_roi
        h, w = frame.shape[:2]
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(w, x2), min(h, y2)
        roi = frame[y1c:y2c, x1c:x2c]

        if roi.size == 0:
            return

        fg = self.bg_sub.apply(roi)
        _, thresh = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

        roi_area = roi.shape[0] * roi.shape[1]
        motion_pixels = cv2.countNonZero(thresh)
        motion_ratio = motion_pixels / roi_area if roi_area > 0 else 0

        self.drawer_confidence = min(motion_ratio * 4, 1.0)

        if motion_ratio > 0.12:
            self.stable_open_frames += 1
            self.stable_closed_frames = 0
        else:
            self.stable_closed_frames += 1
            self.stable_open_frames = 0

        prev = self.drawer_state
        if self.stable_open_frames >= self.STABLE_THRESHOLD:
            self.drawer_state = "open"
        elif self.stable_closed_frames >= self.STABLE_THRESHOLD:
            self.drawer_state = "closed"

        if self.drawer_state != prev:
            self.drawer_changed_time = time.time()

    # ──────────────────────────────────────────
    # FEATURE 2: Person Detection (YOLOv8)
    # ──────────────────────────────────────────
    def detect_person(self, frame):
        if self.person_model is None:
            self.person_present = True
            self.person_count = 1
            self.person_boxes = []
            return

        if self.frame_count % self.yolo_skip != 0:
            return

        results = self.person_model(frame, verbose=False, classes=[0],
                                     conf=self.person_conf_threshold)
        boxes = []
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                bbox = box.xyxy[0].tolist()
                boxes.append({
                    "bbox": [int(b) for b in bbox],
                    "conf": round(conf, 2),
                })

        self.person_boxes = boxes
        self.person_count = len(boxes)
        self.person_present = self.person_count > 0

    # ──────────────────────────────────────────
    # FEATURE 3: Hand Action Recognition (MediaPipe Tasks)
    # ──────────────────────────────────────────
    def detect_hands(self, frame):
        if self.hand_landmarker is None:
            self.hands_visible = False
            self.action_label = "no_mediapipe"
            self.suspicion_score = 0.0
            return

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # MediaPipe Tasks VIDEO mode needs monotonically increasing timestamp
        self.mp_timestamp_ms += 33  # ~30fps

        # ── Hands ──
        self.hand_positions = []
        self.hands_visible = False
        self.last_hand_landmarks = []

        try:
            hand_result = self.hand_landmarker.detect_for_video(
                mp_image, self.mp_timestamp_ms
            )
            if hand_result.hand_landmarks:
                self.hands_visible = True
                self.last_hand_visible_time = time.time()

                for hand_lms in hand_result.hand_landmarks:
                    wrist = hand_lms[WRIST]
                    mid_tip = hand_lms[MIDDLE_FINGER_TIP]
                    idx_tip = hand_lms[INDEX_FINGER_TIP]
                    self.hand_positions.append({
                        "wrist": (wrist.x, wrist.y),
                        "fingertip": (mid_tip.x, mid_tip.y),
                        "index_tip": (idx_tip.x, idx_tip.y),
                    })
                    self.last_hand_landmarks.append(hand_lms)
        except Exception as e:
            pass  # skip frame on error

        # ── Pose ──
        self.last_pose_landmarks = None
        self.hip_y = 0.7

        if self.pose_landmarker:
            try:
                pose_result = self.pose_landmarker.detect_for_video(
                    mp_image, self.mp_timestamp_ms
                )
                if pose_result.pose_landmarks:
                    pose_lms = pose_result.pose_landmarks[0]
                    self.last_pose_landmarks = pose_lms
                    # Left hip = 23, Right hip = 24
                    lh_y = pose_lms[23].y
                    rh_y = pose_lms[24].y
                    self.hip_y = (lh_y + rh_y) / 2
            except Exception:
                pass

        # ── Classify Action ──
        self._classify_action()

        # ── Update history ──
        now = time.time()
        self.hand_history.append((now, list(self.hand_positions), self.action_label))
        self.hand_history = [h for h in self.hand_history if now - h[0] < 5.0]

    def _classify_action(self):
        """Classify hand movement into action categories."""
        if not self.hands_visible:
            hidden_dur = (time.time() - self.last_hand_visible_time
                          if self.last_hand_visible_time > 0 else 0)
            if hidden_dur > 0.8:
                self.action_label = "concealment"
                self.suspicion_score = min(hidden_dur / 3.0, 1.0)
            else:
                self.action_label = "idle"
                self.suspicion_score = 0.1
            return

        for hp in self.hand_positions:
            wy = hp["wrist"][1]

            pocket_low = max(self.hip_y - 0.05, 0.55)
            pocket_high = min(self.hip_y + 0.15, 0.95)

            if pocket_low <= wy <= pocket_high:
                # Was hand near drawer recently?
                drawer_y_low, drawer_y_high = 0.35, 0.65
                if self.drawer_roi and self.fh > 0:
                    drawer_y_low = self.drawer_roi[1] / self.fh
                    drawer_y_high = self.drawer_roi[3] / self.fh

                recent_near_drawer = False
                for ts, positions, _ in self.hand_history[-15:]:
                    for p in positions:
                        pw = p.get("wrist", (0, 0))
                        if drawer_y_low <= pw[1] <= drawer_y_high:
                            recent_near_drawer = True
                            break
                    if recent_near_drawer:
                        break

                if recent_near_drawer:
                    self.action_label = "hand_to_pocket"
                    self.suspicion_score = 0.85
                else:
                    self.action_label = "hand_to_pocket"
                    self.suspicion_score = 0.55
                return

        self.action_label = "standard_handling"
        self.suspicion_score = 0.05

    # ──────────────────────────────────────────
    # ANOMALY RULES
    # ──────────────────────────────────────────
    def check_anomalies(self):
        now = time.time()
        pos_active = (self.pos_authorized
                      and (now - self.pos_auth_time < self.pos_auth_window))

        # RULE 1: LOGICAL ANOMALY — Drawer opened without POS sale
        if (self.drawer_state == "open"
                and not pos_active
                and now - self.drawer_changed_time < 1.0):
            self._fire_alert(
                "LOGICAL_ANOMALY",
                "Drawer OPENED without POS sale command!",
                "HIGH", 0.90,
            )

        # RULE 2: PHYSICAL ANOMALY — Drawer open but no person
        if self.drawer_state == "open" and not self.person_present:
            self._fire_alert(
                "PHYSICAL_ANOMALY",
                "Drawer OPEN but NO PERSON at counter -- tampering!",
                "CRITICAL", 0.95,
            )

        # RULE 3: BEHAVIORAL ANOMALY — Suspicious hand movement
        if (self.drawer_state == "open"
                and self.person_present
                and self.action_label in ("hand_to_pocket", "concealment")
                and self.suspicion_score > 0.5):
            sev = "MEDIUM" if self.suspicion_score < 0.75 else "HIGH"
            self._fire_alert(
                "BEHAVIORAL_ANOMALY",
                f"Suspicious '{self.action_label}' detected! Score: {self.suspicion_score:.2f}",
                sev, self.suspicion_score,
            )

    def _fire_alert(self, alert_type, description, severity, score):
        now = time.time()
        last = self.alert_cooldowns.get(alert_type, 0)
        if now - last < self.COOLDOWN_SEC:
            return
        self.alert_cooldowns[alert_type] = now
        alert = {
            "type": alert_type,
            "description": description,
            "severity": severity,
            "score": round(score, 2),
            "time": now,
        }
        self.alerts.append(alert)
        sev_icon = {"CRITICAL": "!!!", "HIGH": "!!", "MEDIUM": "!"}
        print(f"\n  {sev_icon.get(severity, '!')} ALERT [{severity}] {alert_type}: {description}")

    # ──────────────────────────────────────────
    # DRAW OVERLAYS
    # ──────────────────────────────────────────
    def draw_overlays(self, frame):
        h, w = frame.shape[:2]

        # ── DRAWER ROI ──
        x1, y1, x2, y2 = self.drawer_roi
        if self.drawer_state == "open":
            col = (0, 255, 0)
            label = "DRAWER: OPEN"
        else:
            col = (100, 100, 100)
            label = "DRAWER: CLOSED"

        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 12), (x1 + tw + 8, y1), col, -1)
        cv2.putText(frame, label, (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

        # Confidence bar
        bar_w = max(x2 - x1 - 10, 20)
        bar_filled = int(bar_w * self.drawer_confidence)
        cv2.rectangle(frame, (x1+5, y2-18), (x1+5+bar_w, y2-5), (50,50,50), -1)
        bar_col = (0,200,0) if self.drawer_confidence < 0.5 else (0,200,255)
        cv2.rectangle(frame, (x1+5, y2-18), (x1+5+bar_filled, y2-5), bar_col, -1)

        # ── PERSON BOXES ──
        for pb in self.person_boxes:
            bx1, by1, bx2, by2 = pb["bbox"]
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 200, 0), 2)
            cv2.putText(frame, f"Person {pb['conf']}", (bx1, by1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2, cv2.LINE_AA)

        # ── HAND LANDMARKS ──
        for hand_lms in self.last_hand_landmarks:
            _draw_hand_landmarks(frame, hand_lms, w, h)

        # ── POSE LANDMARKS ──
        if self.last_pose_landmarks:
            _draw_pose_landmarks(frame, self.last_pose_landmarks, w, h)

        # ── Wrist dots (colour = action) ──
        for hp in self.hand_positions:
            wx = int(hp["wrist"][0] * w)
            wy = int(hp["wrist"][1] * h)
            ac = (0,255,0) if self.action_label == "standard_handling" else (0,0,255)
            cv2.circle(frame, (wx, wy), 10, ac, -1)
            cv2.circle(frame, (wx, wy), 10, (255,255,255), 2)

        # ── STATUS PANEL (top-left) ──
        panel_h = 200
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (380, panel_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        y = 20
        cv2.putText(frame, "PetPooja Theft Detection - LIVE", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA)
        y += 28

        # Feature 1
        dcol = (0,255,0) if self.drawer_state == "open" else (120,120,120)
        cv2.putText(frame,
                    f"[1] Drawer: {self.drawer_state.upper()} ({self.drawer_confidence:.0%})",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, dcol, 1, cv2.LINE_AA)
        y += 22

        # Feature 2
        pcol = (0,255,0) if self.person_present else (0,0,255)
        cv2.putText(frame,
                    f"[2] Person: {'YES' if self.person_present else 'NO'} ({self.person_count})",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, pcol, 1, cv2.LINE_AA)
        y += 22

        # Feature 3
        acol = (0,255,0) if self.action_label == "standard_handling" else (
            (0,0,255) if self.suspicion_score > 0.5 else (0,200,255)
        )
        cv2.putText(frame,
                    f"[3] Action: {self.action_label} ({self.suspicion_score:.2f})",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, acol, 1, cv2.LINE_AA)
        y += 22

        # Hands
        hcol = (0,255,0) if self.hands_visible else (0,0,200)
        cv2.putText(frame,
                    f"    Hands: {'VISIBLE' if self.hands_visible else 'NOT VISIBLE'}",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, hcol, 1, cv2.LINE_AA)
        y += 22

        # POS
        now = time.time()
        pos_active = self.pos_authorized and (now - self.pos_auth_time < self.pos_auth_window)
        pos_col = (0,255,0) if pos_active else (120,120,120)
        pos_txt = "POS: AUTHORIZED" if pos_active else "POS: No active sale"
        cv2.putText(frame, pos_txt, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, pos_col, 1, cv2.LINE_AA)

        # ── CONTROLS (top-right) ──
        ctrl_x = w - 340
        for i, txt in enumerate([
            "p = Simulate POS Sale",
            "d = Toggle drawer | a = Re-select ROI",
            "r = Reset alerts | q = Quit",
        ]):
            cv2.putText(frame, txt, (ctrl_x, 20 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180,180,180), 1, cv2.LINE_AA)

        # ── ALERT BANNER (bottom) ──
        recent = [a for a in self.alerts[-5:] if now - a["time"] < 12]
        if recent:
            banner_h = 30 * len(recent) + 10
            cv2.rectangle(frame, (0, h - banner_h), (w, h), (10, 10, 60), -1)

            for i, alert in enumerate(recent):
                if alert["severity"] == "CRITICAL":
                    acol = (80, 80, 255)
                elif alert["severity"] == "HIGH":
                    acol = (0, 80, 200)
                else:
                    acol = (0, 140, 200)

                ay = h - banner_h + 5 + i * 30
                cv2.rectangle(frame, (5, ay), (w - 5, ay + 25), acol, -1)
                txt = f"[{alert['severity']}] {alert['type']}: {alert['description']}"
                if len(txt) > 90:
                    txt = txt[:87] + "..."
                cv2.putText(frame, txt, (10, ay + 17),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1, cv2.LINE_AA)

        return frame

    # ──────────────────────────────────────────
    # MAIN LOOP
    # ──────────────────────────────────────────
    def run(self):
        print("\n" + "=" * 60)
        print("  PetPooja - Live Theft Detection Demo")
        print("  3 Features: Drawer + Person + Hand Action")
        print("=" * 60)

        cap = cv2.VideoCapture(self.video_source)
        if not cap.isOpened():
            print(f"  [ERROR] Cannot open: {self.video_source}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"  [OK] Video opened: {actual_w}x{actual_h}")

        # Try auto-detect first, then fall back to manual
        if not self.select_roi(cap, auto=True):
            cap.release()
            cv2.destroyAllWindows()
            return

        if isinstance(self.video_source, str):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Show the detected ROI for confirmation
        print(f"\n  Drawer ROI: {self.drawer_roi}")
        print("\n" + "=" * 60)
        print("  LIVE DETECTION ACTIVE (drawer auto-detected!)")
        print("  p = POS Sale  |  d = Toggle drawer")
        print("  a = Re-select drawer ROI manually")
        print("  r = Reset alerts  |  q = Quit")
        print("=" * 60 + "\n")

        win = "PetPooja - Theft Detection Demo"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        fps_time = time.time()
        fps_count = 0
        fps_display = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                if isinstance(self.video_source, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.mp_timestamp_ms = 0  # reset timestamp for loop
                    continue
                else:
                    continue

            self.fh, self.fw = frame.shape[:2]
            self.frame_count += 1

            # ── Run 3 features ──
            self.detect_drawer(frame)
            self.detect_person(frame)
            self.detect_hands(frame)

            # ── Check anomaly rules ──
            self.check_anomalies()

            # ── Draw ──
            display = self.draw_overlays(frame.copy())

            # FPS
            fps_count += 1
            if time.time() - fps_time >= 1.0:
                fps_display = fps_count
                fps_count = 0
                fps_time = time.time()
            cv2.putText(display, f"FPS: {fps_display}",
                        (self.fw - 100, self.fh - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,200,0), 1, cv2.LINE_AA)

            cv2.imshow(win, display)

            # ── Keyboard ──
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                self.pos_authorized = True
                self.pos_auth_time = time.time()
                print(f"  [POS] Cash Sale authorized for {self.pos_auth_window}s")
            elif key == ord('d'):
                self.drawer_state = ("open" if self.drawer_state == "closed"
                                     else "closed")
                self.drawer_changed_time = time.time()
                print(f"  [DRAWER] Manually toggled: {self.drawer_state.upper()}")
            elif key == ord('a'):
                # Manual ROI re-selection
                cv2.destroyWindow(win)
                if isinstance(self.video_source, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.drawer_roi = None
                if not self.select_roi(cap, auto=False):
                    break
                if isinstance(self.video_source, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.bg_sub = cv2.createBackgroundSubtractorMOG2(
                    history=300, varThreshold=40, detectShadows=False
                )
                self.mp_timestamp_ms = 0
                cv2.namedWindow(win, cv2.WINDOW_NORMAL)
                print(f"  [ROI] New drawer ROI: {self.drawer_roi}")
            elif key == ord('r'):
                self.alerts.clear()
                self.alert_cooldowns.clear()
                print("  [RESET] All alerts cleared.")

        cap.release()
        cv2.destroyAllWindows()
        if self.hand_landmarker:
            self.hand_landmarker.close()
        if self.pose_landmarker:
            self.pose_landmarker.close()

        print("\n" + "=" * 60)
        print("  SESSION SUMMARY")
        print("=" * 60)
        print(f"  Total alerts fired: {len(self.alerts)}")
        for atype in ["LOGICAL_ANOMALY", "PHYSICAL_ANOMALY", "BEHAVIORAL_ANOMALY"]:
            count = sum(1 for a in self.alerts if a["type"] == atype)
            if count > 0:
                print(f"    {atype}: {count}")
        print("=" * 60)
        print("  Goodbye!\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        src = sys.argv[1]
        if not os.path.exists(src):
            print(f"  [ERROR] File not found: {src}")
            sys.exit(1)
        print(f"  [INFO] Using video file: {src}")
    else:
        src = 0
        print("  [INFO] Using webcam (pass video path as argument for file)")

    demo = LiveDemo(video_source=src)
    demo.run()
