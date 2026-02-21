"""
Notification dispatchers for theft alerts.
Supports webhook (HTTP POST) and email (stub) notifications.
"""

import json
import logging
import urllib.request
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime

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

    def __init__(self, to_address: str, smtp_config: dict):
        self.to_address = to_address
        self.smtp_config = smtp_config

    def send(self, alert_record: dict):
        """Send a formatted HTML email alert."""
        if not self.smtp_config or not self.smtp_config.get("server"):
            logger.warning("SMTP not configured. Email suppressed.")
            return

        msg = MIMEMultipart()
        msg['From'] = self.smtp_config.get('user', 'alerts@security.sys')
        msg['To'] = self.to_address
        msg['Subject'] = f"POS ALERT: {alert_record['type']} ({alert_record['severity']})"

        dt = datetime.fromtimestamp(alert_record['timestamp']).strftime('%Y-%m-%d %H:%M:%S')
        severity_color = "#d93025" if alert_record['severity'] == "CRITICAL" else "#f29900"

        html = f"""
        <html>
          <body style="font-family: Arial, sans-serif; color: #333;">
            <div style="max-width: 600px; border: 1px solid #eee; padding: 20px;">
              <h2 style="color: {severity_color};">Security Anomaly Detected</h2>
              <p><strong>Type:</strong> {alert_record['type']}</p>
              <p><strong>Severity:</strong> <span style="color: {severity_color};">{alert_record['severity']}</span></p>
              <p><strong>Time:</strong> {dt}</p>
              <p><strong>Impact Score:</strong> {alert_record['score']:.2f}</p>
              <div style="background: #f9f9f9; padding: 15px; border-left: 4px solid {severity_color}; margin: 15px 0;">
                <strong>Description:</strong><br>{alert_record['description']}
              </div>
              <p style="font-size: 12px; color: #888;">This is an automated message from the PetPooja Live Detection Engine.</p>
            </div>
          </body>
        </html>
        """
        msg.attach(MIMEText(html, 'html'))

        try:
            server = smtplib.SMTP(self.smtp_config['server'], self.smtp_config['port'])
            if self.smtp_config.get('use_tls'):
                server.starttls()
            server.login(self.smtp_config['user'], self.smtp_config['password'])
            server.send_message(msg)
            server.quit()
            logger.info(f"Email alert sent to {self.to_address}")
        except Exception as e:
            logger.error(f"Failed to send email alert: {e}")
