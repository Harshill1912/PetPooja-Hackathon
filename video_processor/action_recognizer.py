"""
Recognizes hand actions using MediaPipe Hands + Pose.

Classifies biller hand movements into:
  - standard_handling : Normal cash handling (hands near drawer)
  - hand_to_pocket    : Hand moves from drawer area toward hip/pocket
  - concealment       : Hands hidden from view for extended period
  - idle              : No significant hand movement
"""

import cv2
import numpy as np
from utils.logger import setup_logger

logger = setup_logger("action_recognizer")

try:
    import mediapipe as mp
    MP_AVAILABLE = True
except ImportError:
    MP_AVAILABLE = False
    logger.warning("mediapipe not installed — action recognition disabled.")


class ActionRecognizer:
    """Analyzes biller hand movements to detect suspicious activity."""

    # Normalized Y-range definitions
    POCKET_REGION_Y = (0.6, 0.85)
    DRAWER_REGION_Y = (0.4, 0.7)
    CONCEALMENT_DURATION_MS = 800  # hands hidden > this → suspicious

    def __init__(self, config: dict):
        self.threshold = config["detection"]["suspicious_action_threshold"]
        self._hand_history = []
        self._last_hand_visible_ts = None

        if MP_AVAILABLE:
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.4,
            )
            self.mp_pose = mp.solutions.pose
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                min_detection_confidence=0.5,
            )
            logger.info("Action recognizer initialized with MediaPipe.")
        else:
            self.hands = None
            self.pose = None
            logger.warning("Action recognizer running in stub mode (no MediaPipe).")

    def analyze(self, frame, timestamp_ms: float) -> dict:
        """
        Analyze hand actions in the given frame.

        Args:
            frame: BGR video frame.
            timestamp_ms: Frame timestamp in epoch milliseconds.

        Returns:
            dict with keys: action, suspicion_score, hands_visible,
                            hand_positions, timestamp_ms
        """
        if self.hands is None:
            return {
                "action": "standard_handling",
                "suspicion_score": 0.0,
                "hands_visible": True,
                "hand_positions": [],
                "timestamp_ms": timestamp_ms,
            }

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ── Hand Detection ──
        hand_results = self.hands.process(rgb_frame)
        hand_positions = []
        hands_visible = False

        if hand_results.multi_hand_landmarks:
            hands_visible = True
            self._last_hand_visible_ts = timestamp_ms
            for hand_landmarks in hand_results.multi_hand_landmarks:
                wrist = hand_landmarks.landmark[self.mp_hands.HandLandmark.WRIST]
                middle_tip = hand_landmarks.landmark[
                    self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP
                ]
                hand_positions.append({
                    "wrist": (wrist.x, wrist.y),
                    "fingertip": (middle_tip.x, middle_tip.y),
                })

        # ── Pose Detection (for pocket/hip reference) ──
        pose_results = self.pose.process(rgb_frame)
        hip_y = 0.7  # default
        if pose_results.pose_landmarks:
            left_hip = pose_results.pose_landmarks.landmark[
                self.mp_pose.PoseLandmark.LEFT_HIP
            ]
            right_hip = pose_results.pose_landmarks.landmark[
                self.mp_pose.PoseLandmark.RIGHT_HIP
            ]
            hip_y = (left_hip.y + right_hip.y) / 2

        # ── Classify Action ──
        action_label, suspicion_score = self._classify_action(
            hand_positions, hands_visible, hip_y, timestamp_ms
        )

        # Update history (keep last 5 seconds)
        self._hand_history.append((timestamp_ms, hand_positions, action_label))
        self._hand_history = [
            h for h in self._hand_history if timestamp_ms - h[0] < 5000
        ]

        return {
            "action": action_label,
            "suspicion_score": suspicion_score,
            "hands_visible": hands_visible,
            "hand_positions": hand_positions,
            "timestamp_ms": timestamp_ms,
        }

    def _classify_action(self, hand_positions, hands_visible, hip_y, timestamp_ms):
        """
        Classify hand action and return (action_label, suspicion_score).

        Actions:
          standard_handling, hand_to_pocket, concealment, idle
        """
        # ── Case: Hands not visible ──
        if not hands_visible:
            hidden_duration = 0
            if self._last_hand_visible_ts is not None:
                hidden_duration = timestamp_ms - self._last_hand_visible_ts
            if hidden_duration > self.CONCEALMENT_DURATION_MS:
                return "concealment", min(hidden_duration / 3000, 1.0)
            return "idle", 0.1

        # ── Case: Hands visible — check trajectories ──
        for hp in hand_positions:
            wy = hp["wrist"][1]

            # Adjust pocket region relative to detected hip
            pocket_low = max(hip_y - 0.05, self.POCKET_REGION_Y[0])
            pocket_high = min(hip_y + 0.15, self.POCKET_REGION_Y[1] + 0.1)

            if pocket_low <= wy <= pocket_high:
                # Was the hand near the drawer recently?
                recent_near_drawer = any(
                    any(
                        self.DRAWER_REGION_Y[0] <= p["wrist"][1] <= self.DRAWER_REGION_Y[1]
                        for p in positions
                    )
                    for ts, positions, _ in self._hand_history[-10:]
                    if positions
                )
                if recent_near_drawer:
                    return "hand_to_pocket", 0.85
                return "hand_to_pocket", 0.55

        # Default: normal cash handling
        return "standard_handling", 0.05
