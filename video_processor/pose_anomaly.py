"""
PoseLift-Inspired Pose Anomaly Detector
=========================================
Based on WACV 2025 paper "Exploring Pose-Based Anomaly Detection for Retail Security"
(TeCSAR-UNCC/PoseLift).

Approach:
  1. Extract pose keypoints from MediaPipe per frame
  2. Compute behavioral features from keypoints:
     - Joint angles (elbow, shoulder, hip)
     - Hand-to-body distances (hand-to-hip, hand-to-pocket)
     - Movement velocity and acceleration
     - Asymmetry between left/right hands
     - Body lean / posture changes
  3. Build a statistical model of "normal" cashier behavior from initial frames
  4. Score each frame against the normal model (z-score anomaly detection)
  5. High anomaly score = suspicious behavior (theft, concealment, pocketing)

Integration:
  - Used by DashboardAIBridge.process_frame() after pose landmarks are extracted
  - Provides anomaly_score and anomaly_type for the detection pipeline
  - Feeds into AnomalyRules for final alert generation
"""

import math
import time
import numpy as np
from collections import deque

# MediaPipe Pose landmark indices
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26


class PoseAnomalyDetector:
    """
    Real-time pose-based anomaly detector using statistical deviation scoring.
    Learns normal cashier pose patterns during a calibration window,
    then flags deviations as anomalies.
    """

    CALIBRATION_FRAMES = 90  # ~3 seconds at 30fps to learn "normal"

    def __init__(self, config: dict = None):
        config = config or {}
        self.anomaly_threshold = config.get("detection", {}).get(
            "pose_anomaly_threshold", 2.5  # z-score threshold
        )

        # Feature history for calibration
        self._feature_history = deque(maxlen=300)
        self._calibrated = False
        self._calibration_count = 0

        # Normal distribution parameters (mean + std for each feature)
        self._feature_mean = None
        self._feature_std = None

        # Output state
        self.anomaly_score = 0.0
        self.anomaly_type = "NORMAL"
        self.feature_names = [
            "left_elbow_angle", "right_elbow_angle",
            "left_shoulder_angle", "right_shoulder_angle",
            "hand_distance_ratio",
            "left_hand_hip_dist", "right_hand_hip_dist",
            "body_lean_angle",
            "hand_velocity_left", "hand_velocity_right",
            "hand_asymmetry",
            "wrist_below_hip",
        ]

        self._prev_left_wrist = None
        self._prev_right_wrist = None
        self._prev_time = 0

        # Smoothed anomaly score
        self._score_history = deque(maxlen=15)

    def reset(self):
        self._feature_history.clear()
        self._calibrated = False
        self._calibration_count = 0
        self._feature_mean = None
        self._feature_std = None
        self.anomaly_score = 0.0
        self.anomaly_type = "NORMAL"
        self._prev_left_wrist = None
        self._prev_right_wrist = None
        self._score_history.clear()

    def process_pose(self, pose_landmarks, frame_h=1, frame_w=1):
        """
        Process a single frame's pose landmarks.

        Args:
            pose_landmarks: MediaPipe PoseLandmarker result (list of landmarks)
                            Each landmark has .x, .y, .visibility
            frame_h, frame_w: Frame dimensions for normalization

        Returns:
            dict with anomaly_score, anomaly_type, features, is_calibrated
        """
        if pose_landmarks is None or len(pose_landmarks) < 27:
            return {
                "anomaly_score": 0.0,
                "anomaly_type": "NO_POSE",
                "is_calibrated": self._calibrated,
                "features": {},
            }

        features = self._extract_features(pose_landmarks, frame_h, frame_w)
        feature_vec = np.array([features[name] for name in self.feature_names])

        now = time.time()

        # Calibration phase: learn normal behavior
        if not self._calibrated:
            self._feature_history.append(feature_vec)
            self._calibration_count += 1

            if self._calibration_count >= self.CALIBRATION_FRAMES:
                self._calibrate()

            return {
                "anomaly_score": 0.0,
                "anomaly_type": "CALIBRATING",
                "is_calibrated": False,
                "features": features,
                "calibration_progress": self._calibration_count / self.CALIBRATION_FRAMES,
            }

        # Detection phase: score against normal model
        z_scores = np.abs(
            (feature_vec - self._feature_mean) /
            np.maximum(self._feature_std, 1e-6)
        )

        # Weighted composite score (some features matter more)
        weights = np.array([
            0.6, 0.6,    # elbow angles
            0.5, 0.5,    # shoulder angles
            0.7,          # hand distance ratio
            1.0, 1.0,    # hand-to-hip distance (key theft indicator)
            0.4,          # body lean
            0.8, 0.8,    # hand velocity
            0.9,          # hand asymmetry
            1.2,          # wrist below hip (reaching into pocket)
        ])

        weighted_score = np.sum(z_scores * weights) / np.sum(weights)
        self._score_history.append(weighted_score)
        smoothed = np.mean(self._score_history)

        self.anomaly_score = round(float(smoothed), 3)

        # Classify anomaly type based on which features are most deviant
        self.anomaly_type = self._classify_anomaly(z_scores, features)

        # Continue updating the normal model with non-anomalous frames
        if smoothed < self.anomaly_threshold * 0.7:
            self._feature_history.append(feature_vec)
            if len(self._feature_history) % 30 == 0:
                self._calibrate()

        return {
            "anomaly_score": self.anomaly_score,
            "anomaly_type": self.anomaly_type,
            "is_calibrated": True,
            "features": features,
            "z_scores": {name: round(float(z), 2)
                         for name, z in zip(self.feature_names, z_scores)},
            "threshold": self.anomaly_threshold,
        }

    def _extract_features(self, landmarks, h, w):
        """Extract behavioral features from pose keypoints."""

        def pt(idx):
            lm = landmarks[idx]
            return np.array([lm.x * w, lm.y * h])

        def vis(idx):
            return landmarks[idx].visibility if hasattr(landmarks[idx], 'visibility') else 0.5

        def angle(a, b, c):
            ba = a - b
            bc = c - b
            cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
            return math.degrees(math.acos(np.clip(cos, -1, 1)))

        ls = pt(LEFT_SHOULDER)
        rs = pt(RIGHT_SHOULDER)
        le = pt(LEFT_ELBOW)
        re = pt(RIGHT_ELBOW)
        lw = pt(LEFT_WRIST)
        rw = pt(RIGHT_WRIST)
        lh = pt(LEFT_HIP)
        rh = pt(RIGHT_HIP)

        # Joint angles
        left_elbow_angle = angle(ls, le, lw) / 180.0
        right_elbow_angle = angle(rs, re, rw) / 180.0
        left_shoulder_angle = angle(le, ls, lh) / 180.0
        right_shoulder_angle = angle(re, rs, rh) / 180.0

        # Hand-to-body distances (normalized by shoulder width)
        shoulder_width = np.linalg.norm(ls - rs) + 1e-6
        left_hand_hip = np.linalg.norm(lw - lh) / shoulder_width
        right_hand_hip = np.linalg.norm(rw - rh) / shoulder_width

        # Hand distance ratio (how far apart are the hands relative to normal)
        hand_dist = np.linalg.norm(lw - rw) / shoulder_width

        # Body lean angle
        mid_shoulder = (ls + rs) / 2
        mid_hip = (lh + rh) / 2
        body_vec = mid_shoulder - mid_hip
        lean_angle = math.degrees(math.atan2(body_vec[0], -body_vec[1] + 1e-8)) / 90.0

        # Hand velocities
        now = time.time()
        dt = max(now - self._prev_time, 1e-3) if self._prev_time > 0 else 0.033
        left_vel = 0.0
        right_vel = 0.0
        if self._prev_left_wrist is not None:
            left_vel = np.linalg.norm(lw - self._prev_left_wrist) / (shoulder_width * dt)
        if self._prev_right_wrist is not None:
            right_vel = np.linalg.norm(rw - self._prev_right_wrist) / (shoulder_width * dt)

        self._prev_left_wrist = lw.copy()
        self._prev_right_wrist = rw.copy()
        self._prev_time = now

        # Hand asymmetry (one hand doing something different from the other)
        asymmetry = abs(left_vel - right_vel) / (max(left_vel, right_vel) + 1e-6)

        # Wrist below hip indicator (reaching into pocket/below counter)
        wrist_below = 0.0
        if lw[1] > lh[1] + 20:
            wrist_below += (lw[1] - lh[1]) / h
        if rw[1] > rh[1] + 20:
            wrist_below += (rw[1] - rh[1]) / h

        return {
            "left_elbow_angle": left_elbow_angle,
            "right_elbow_angle": right_elbow_angle,
            "left_shoulder_angle": left_shoulder_angle,
            "right_shoulder_angle": right_shoulder_angle,
            "hand_distance_ratio": hand_dist,
            "left_hand_hip_dist": left_hand_hip,
            "right_hand_hip_dist": right_hand_hip,
            "body_lean_angle": lean_angle,
            "hand_velocity_left": min(left_vel, 5.0),
            "hand_velocity_right": min(right_vel, 5.0),
            "hand_asymmetry": asymmetry,
            "wrist_below_hip": wrist_below,
        }

    def _calibrate(self):
        """Compute mean and std from collected normal frames."""
        if len(self._feature_history) < 20:
            return

        data = np.array(list(self._feature_history))
        self._feature_mean = np.mean(data, axis=0)
        self._feature_std = np.std(data, axis=0)
        self._feature_std = np.maximum(self._feature_std, 0.01)
        self._calibrated = True

    def _classify_anomaly(self, z_scores, features):
        """Determine the type of anomaly based on which features deviate most."""
        if self.anomaly_score < self.anomaly_threshold:
            return "NORMAL"

        # Check specific patterns
        hand_hip_z = max(z_scores[5], z_scores[6])  # hand-to-hip
        wrist_z = z_scores[11]                        # wrist below hip
        velocity_z = max(z_scores[8], z_scores[9])    # hand velocity
        asymmetry_z = z_scores[10]                    # hand asymmetry

        if wrist_z > 3.0 and hand_hip_z > 2.0:
            return "POCKETING"
        elif velocity_z > 3.0:
            return "FAST_MOVEMENT"
        elif asymmetry_z > 3.0:
            return "ASYMMETRIC_HANDS"
        elif hand_hip_z > 2.5:
            return "HAND_NEAR_BODY"
        else:
            return "POSE_DEVIATION"

    def get_status(self):
        """Get current status for dashboard display."""
        return {
            "score": self.anomaly_score,
            "type": self.anomaly_type,
            "calibrated": self._calibrated,
            "calibration_progress": min(
                self._calibration_count / self.CALIBRATION_FRAMES, 1.0
            ),
            "threshold": self.anomaly_threshold,
            "is_anomaly": self.anomaly_score >= self.anomaly_threshold,
        }
