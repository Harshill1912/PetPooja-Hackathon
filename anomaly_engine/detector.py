"""
Anomaly Detector — combines rule-based checks into a final anomaly verdict.

Evaluates correlated events against all anomaly rules, computes a weighted
composite score, and decides whether to trigger an alert.
"""

from anomaly_engine.rules import AnomalyRules
from utils.logger import setup_logger

logger = setup_logger("anomaly_detector")


class AnomalyDetector:
    """Evaluates correlated events and produces anomaly verdicts."""

    SEVERITY_ORDER = {"CRITICAL": 3, "HIGH": 2, "MEDIUM": 1, "LOW": 0}

    def __init__(self, config: dict):
        self.weights = {
            "LOGICAL_ANOMALY": config["anomaly"]["weight_logical"],
            "PHYSICAL_ANOMALY": config["anomaly"]["weight_physical"],
            "BEHAVIORAL_ANOMALY": config["anomaly"]["weight_behavioral"],
        }
        self.alert_threshold = config["anomaly"]["alert_threshold"]

        logger.info(
            f"Anomaly detector initialized. "
            f"Weights: {self.weights}, Threshold: {self.alert_threshold}"
        )

    def evaluate(self, correlated_event: dict) -> dict:
        """
        Run all anomaly rules and produce a final verdict.

        Args:
            correlated_event: Output from EventCorrelator.

        Returns:
            dict:
                is_anomaly: bool
                anomaly_type: str
                severity: str
                score: float
                details: list of triggered rules
                description: str
                timestamp_ms: float
                frame: numpy array (video snapshot)
        """
        # Run all rule checks
        checks = [
            AnomalyRules.check_logical_anomaly(correlated_event),
            AnomalyRules.check_physical_anomaly(correlated_event),
            AnomalyRules.check_behavioral_anomaly(correlated_event),
        ]
        anomalies = [c for c in checks if c is not None]

        # No anomalies detected
        if not anomalies:
            return {
                "is_anomaly": False,
                "anomaly_type": "NONE",
                "severity": "LOW",
                "score": 0.0,
                "details": [],
                "description": "No anomaly detected.",
                "timestamp_ms": correlated_event["video_event"]["timestamp_ms"],
                "frame": correlated_event["video_event"].get("frame"),
            }

        # ── Compute weighted composite score ──
        weighted_score = sum(
            a["score"] * self.weights.get(a["type"], 0.33)
            for a in anomalies
        )
        max_possible = sum(
            self.weights.get(a["type"], 0.33) for a in anomalies
        )
        final_score = weighted_score / max_possible if max_possible > 0 else 0

        # ── Determine primary anomaly (highest severity) ──
        primary = max(
            anomalies,
            key=lambda a: self.SEVERITY_ORDER.get(a["severity"], 0),
        )

        video_event = correlated_event["video_event"]
        is_anomaly = final_score >= self.alert_threshold

        if is_anomaly:
            logger.warning(
                f"ANOMALY: {primary['type']} | "
                f"severity={primary['severity']} | "
                f"score={final_score:.3f} | "
                f"rules_triggered={len(anomalies)}"
            )

        return {
            "is_anomaly": is_anomaly,
            "anomaly_type": primary["type"],
            "severity": primary["severity"],
            "score": round(final_score, 3),
            "details": anomalies,
            "description": primary["description"],
            "timestamp_ms": video_event["timestamp_ms"],
            "frame": video_event.get("frame"),
        }
