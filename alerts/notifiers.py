"""
Notification dispatchers for theft alerts.
Supports webhook (HTTP POST) and email (stub) notifications.
"""

import json
import logging
import urllib.request

logger = logging.getLogger("notifiers")


class WebhookNotifier:
    """Sends alert data via HTTP POST to a webhook URL."""

    def __init__(self, url: str):
        self.url = url

    def send(self, alert_record: dict):
        """POST alert as JSON to the configured webhook URL."""
        payload = {
            "type": alert_record["type"],
            "severity": alert_record["severity"],
            "score": alert_record["score"],
            "description": alert_record["description"],
            "timestamp": alert_record["timestamp"],
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=data,
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=5)
        logger.info(f"Webhook sent: {alert_record['type']}")


class EmailNotifier:
    """Sends alert notifications via email (stub implementation)."""

    def __init__(self, to_address: str):
        self.to_address = to_address

    def send(self, alert_record: dict):
        """
        Send an email notification.
        
        NOTE: This is a stub. For production, integrate with:
          - smtplib (SMTP)
          - SendGrid API
          - AWS SES
        """
        logger.info(
            f"[EMAIL STUB] Alert → {self.to_address}: "
            f"{alert_record['type']} [{alert_record['severity']}] "
            f"score={alert_record['score']:.3f}"
        )
