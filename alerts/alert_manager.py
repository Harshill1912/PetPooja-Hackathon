"""
Alert Manager — manages the lifecycle of theft alerts.

Features:
  - Cooldown: prevents spamming the same alert type
  - Dispatches to configured notifiers (webhook, email)
  - Maintains an in-memory alert log
"""

import time
import logging
from queue import Queue, Empty
from alerts.notifiers import WebhookNotifier, EmailNotifier

logger = logging.getLogger("alert_manager")


class AlertManager:
    """Processes anomaly detections and dispatches alerts."""

    def __init__(self, alert_config: dict, alert_queue: Queue):
        self.alert_queue = alert_queue
        self.cooldown_sec = alert_config.get("cooldown_seconds", 30)
        self._last_alert_time = {}
        self.alert_log = []

        # Initialize notifiers
        self.notifiers = []
        if alert_config.get("enable_webhook") and alert_config.get("webhook_url"):
            self.notifiers.append(WebhookNotifier(alert_config["webhook_url"]))
        if alert_config.get("enable_email") and alert_config.get("email_to"):
            self.notifiers.append(EmailNotifier(alert_config["email_to"], alert_config.get("smtp", {})))

        logger.info(
            f"Alert manager initialized. "
            f"Cooldown: {self.cooldown_sec}s, "
            f"Notifiers: {len(self.notifiers)}"
        )

    def run(self):
        """
        Main alert processing loop (blocking).
        Run this in a separate thread.
        """
        while True:
            try:
                alert = self.alert_queue.get(timeout=1.0)
            except Empty:
                continue

            anomaly_type = alert.get("anomaly_type", "UNKNOWN")
            now = time.time()

            # Cooldown check
            last_time = self._last_alert_time.get(anomaly_type, 0)
            if now - last_time < self.cooldown_sec:
                logger.debug(f"Alert suppressed (cooldown): {anomaly_type}")
                continue

            self._last_alert_time[anomaly_type] = now

            # Build alert record
            alert_record = {
                "timestamp": now,
                "type": anomaly_type,
                "severity": alert.get("severity", "UNKNOWN"),
                "score": alert.get("score", 0),
                "description": alert.get("description", ""),
                "details": alert.get("details", []),
            }
            self.alert_log.append(alert_record)
            logger.warning(f"ALERT DISPATCHED: {alert_record['type']} "
                           f"[{alert_record['severity']}] "
                           f"score={alert_record['score']:.3f}")

            # Dispatch to notifiers
            for notifier in self.notifiers:
                try:
                    notifier.send(alert_record)
                except Exception as e:
                    logger.error(f"Notifier failed: {e}")

    def get_recent_alerts(self, count: int = 20) -> list:
        """Return the most recent alerts."""
        return self.alert_log[-count:]
