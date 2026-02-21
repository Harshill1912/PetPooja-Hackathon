"""
Anomaly Detector — combines rule-based checks into a final anomaly verdict.

Evaluates correlated events against all anomaly rules, computes a weighted
composite score, and decides whether to trigger an alert.

Also processes per-transaction cash skimming results from the
TransactionTracker and generates CASH_SKIMMING alerts.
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
            "CASH_SKIMMING": config["anomaly"].get("weight_cash_skimming", 0.5),
            "CASH_SHORTAGE": config["anomaly"].get("weight_cash_shortage", 0.4),
            "UNAUTHORIZED_REMOVAL": config["anomaly"].get("weight_unauthorized_removal", 0.35),
            "POSE_ANOMALY": config["anomaly"].get("weight_pose_anomaly", 0.35),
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

        # PoseLift: Check pose anomaly if available
        pose_data = correlated_event.get("video_event", {}).get("pose_anomaly")
        if pose_data:
            checks.append(AnomalyRules.check_pose_anomaly(pose_data))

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

    def evaluate_transaction(self, transaction_result: dict) -> dict | None:
        """
        Evaluate a completed transaction for cash skimming.

        Args:
            transaction_result: Output from TransactionTracker._finalize()

        Returns:
            Alert dict if CASH_SKIMMING detected, else None.
        """
        alert = AnomalyRules.check_cash_skimming(transaction_result)
        if alert:
            logger.warning(
                f"CASH SKIMMING ALERT: TXN={transaction_result['transaction_id']} | "
                f"POS=Rs{transaction_result['pos_amount']:.2f} | "
                f"Theft~Rs{transaction_result['estimated_theft']:.2f}"
            )
            return {
                "is_anomaly": True,
                "anomaly_type": "CASH_SKIMMING",
                "severity": alert["severity"],
                "score": alert["score"],
                "details": [alert],
                "description": alert["description"],
                "timestamp_ms": transaction_result.get("timestamp", 0) * 1000,
                "frame": None,
                "transaction": alert.get("transaction"),
            }
        return None
