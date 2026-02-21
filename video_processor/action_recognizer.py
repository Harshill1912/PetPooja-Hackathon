"""
Recognizes hand actions using MediaPipe Tasks API (Hands + Pose Landmarkers).

Classifies biller hand movements into:
  - standard_handling : Normal cash handling (hands near drawer)
  - hand_to_pocket    : Hand moves from drawer area toward hip/pocket
  - concealment       : Hands hidden from view for extended period
  - idle              : No significant hand movement

Uses the new MediaPipe Tasks Vision API (mediapipe.tasks.python.vision).
"""

import cv2
import os
import time
import numpy as np
from utils.logger import setup_logger

logger = setup_logger("action_recognizer")

# ── Try MediaPipe Tasks API ──
MP_TASKS_OK = False
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MP_TASKS_OK = True
except ImportError:
    logger.warning("mediapipe not installed — action recognition disabled.")


class ActionRecognizer:
    """Analyzes biller hand movements to detect suspicious activity."""

    POCKET_REGION_Y = (0.6, 0.85)
    DRAWER_REGION_Y = (0.4, 0.7)
    CONCEALMENT_DURATION_SEC = 0.8

    def __init__(self, config: dict):
        self.threshold = config.get("detection", {}).get(
            "suspicious_action_threshold", 0.6
        )
        self._hand_history = []
        self._last_hand_visible_time = 0
        self._mp_timestamp_ms = 0

        self.hand_landmarker = None
        self.pose_landmarker = None
        self.last_hand_landmarks = []
        self.last_pose_landmarks = None

        if MP_TASKS_OK:
            hand_model = os.path.join("models", "hand_landmarker.task")
            pose_model = os.path.join("models", "pose_landmarker_lite.task")

            # Download models if not present
            self._ensure_models(hand_model, pose_model)

            if os.path.exists(hand_model):
                try:
                    hand_opts = mp_vision.HandLandmarkerOptions(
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
                        mp_vision.HandLandmarker.create_from_options(hand_opts)
                    )
                    logger.info("Hand landmarker loaded (Tasks API).")
                except Exception as e:
                    logger.warning(f"Failed to load hand landmarker: {e}")

            if os.path.exists(pose_model):
                try:
                    pose_opts = mp_vision.PoseLandmarkerOptions(
                        base_options=mp_python.BaseOptions(
                            model_asset_path=pose_model
                        ),
                        running_mode=mp_vision.RunningMode.VIDEO,
                        min_pose_detection_confidence=0.45,
                        min_pose_presence_confidence=0.45,
                        min_tracking_confidence=0.4,
                    )
                    self.pose_landmarker = (
                        mp_vision.PoseLandmarker.create_from_options(pose_opts)
                    )
                    logger.info("Pose landmarker loaded (Tasks API).")
                except Exception as e:
                    logger.warning(f"Failed to load pose landmarker: {e}")
        else:
            logger.warning(
                "Action recognizer running in stub mode (no MediaPipe)."
            )

    # ------------------------------------------------------------------ #
    def _ensure_models(self, hand_path, pose_path):
        """Download MediaPipe model files if missing."""
        os.makedirs("models", exist_ok=True)
        models = {
            hand_path: (
                "https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/latest/"
                "hand_landmarker.task"
            ),
            pose_path: (
                "https://storage.googleapis.com/mediapipe-models/"
                "pose_landmarker/pose_landmarker_lite/float16/latest/"
                "pose_landmarker_lite.task"
            ),
        }
        for path, url in models.items():
            if not os.path.exists(path):
                try:
                    import urllib.request
                    logger.info(f"Downloading model: {path} ...")
                    urllib.request.urlretrieve(url, path)
                    logger.info(f"Downloaded: {path}")
                except Exception as e:
                    logger.warning(f"Failed to download {path}: {e}")

    # ------------------------------------------------------------------ #
    def analyze(self, frame, timestamp_ms: float) -> dict:
        """
        Analyze hand actions in the given frame.

        Returns:
            dict with: action, suspicion_score, hands_visible,
                       hand_positions, timestamp_ms,
                       hand_landmarks, pose_landmarks
        """
        if self.hand_landmarker is None:
            return {
                "action": "no_mediapipe",
                "suspicion_score": 0.0,
                "hands_visible": False,
                "hand_positions": [],
                "timestamp_ms": timestamp_ms,
                "hand_landmarks": [],
                "pose_landmarks": None,
            }

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Monotonically increasing timestamp for VIDEO mode
        self._mp_timestamp_ms += 33

        hand_positions = []
        hands_visible = False
        self.last_hand_landmarks = []
        self.last_pose_landmarks = None

        # ── Hand detection ──
        try:
            hand_result = self.hand_landmarker.detect_for_video(
                mp_image, self._mp_timestamp_ms
            )
            if hand_result.hand_landmarks:
                hands_visible = True
                self._last_hand_visible_time = time.time()
                for hand_lms in hand_result.hand_landmarks:
                    wrist = hand_lms[0]       # WRIST
                    mid_tip = hand_lms[12]    # MIDDLE_FINGER_TIP
                    idx_tip = hand_lms[8]     # INDEX_FINGER_TIP
                    hand_positions.append({
                        "wrist": (wrist.x, wrist.y),
                        "fingertip": (mid_tip.x, mid_tip.y),
                        "index_tip": (idx_tip.x, idx_tip.y),
                    })
                    self.last_hand_landmarks.append(hand_lms)
        except Exception:
            pass

        # ── Pose detection ──
        hip_y = 0.7
        if self.pose_landmarker:
            try:
                pose_result = self.pose_landmarker.detect_for_video(
                    mp_image, self._mp_timestamp_ms
                )
                if pose_result.pose_landmarks:
                    pose_lms = pose_result.pose_landmarks[0]
                    self.last_pose_landmarks = pose_lms
                    lh_y = pose_lms[23].y   # LEFT_HIP
                    rh_y = pose_lms[24].y   # RIGHT_HIP
                    hip_y = (lh_y + rh_y) / 2
            except Exception:
                pass

        # ── Classify action ──
        action_label, suspicion_score = self._classify_action(
            hand_positions, hands_visible, hip_y, timestamp_ms
        )

        # ── Update history ──
        now = time.time()
        self._hand_history.append((now, hand_positions, action_label))
        self._hand_history = [
            h for h in self._hand_history if now - h[0] < 5.0
        ]

        return {
            "action": action_label,
            "suspicion_score": suspicion_score,
            "hands_visible": hands_visible,
            "hand_positions": hand_positions,
            "timestamp_ms": timestamp_ms,
            "hand_landmarks": self.last_hand_landmarks,
            "pose_landmarks": self.last_pose_landmarks,
        }

    # ------------------------------------------------------------------ #
    def _classify_action(self, hand_positions, hands_visible, hip_y, ts):
        """Classify hand action → (action_label, suspicion_score)."""

        # ── Case: Hands not visible ──
        if not hands_visible:
            hidden_dur = (
                time.time() - self._last_hand_visible_time
                if self._last_hand_visible_time > 0
                else 0
            )
            if hidden_dur > self.CONCEALMENT_DURATION_SEC:
                return "concealment", min(hidden_dur / 3.0, 1.0)
            return "idle", 0.1

        # ── Case: Hands visible — check trajectories ──
        for hp in hand_positions:
            wy = hp["wrist"][1]

            pocket_low = max(hip_y - 0.05, self.POCKET_REGION_Y[0])
            pocket_high = min(hip_y + 0.15, self.POCKET_REGION_Y[1] + 0.1)

            if pocket_low <= wy <= pocket_high:
                recent_near_drawer = any(
                    any(
                        self.DRAWER_REGION_Y[0]
                        <= p["wrist"][1]
                        <= self.DRAWER_REGION_Y[1]
                        for p in positions
                    )
                    for ts_h, positions, _ in self._hand_history[-10:]
                    if positions
                )
                if recent_near_drawer:
                    return "hand_to_pocket", 0.85
                return "hand_to_pocket", 0.55

        return "standard_handling", 0.05

    # ------------------------------------------------------------------ #
    def reset_timestamp(self):
        """Reset MediaPipe timestamp (call when video source changes)."""
        self._mp_timestamp_ms = 0

    def close(self):
        """Clean up MediaPipe resources."""
        if self.hand_landmarker:
            self.hand_landmarker.close()
        if self.pose_landmarker:
            self.pose_landmarker.close()
