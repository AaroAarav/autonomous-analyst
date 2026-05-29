# services/alerts/notifier.py
import json
import urllib.request
from core.config import settings
from core.logger import log

class AlertManager:
    """
    Handles dispatching critical alerts to external systems via Webhooks.
    """
    def __init__(self):
        self.webhook_url = settings.ALERT_WEBHOOK_URL
        if not self.webhook_url:
            log.warning("ALERT_WEBHOOK_URL is not set. Alerts will only be logged locally.")

    def dispatch_webhook(self, state: dict):
        """
        Formats the LangGraph state and pushes it to the configured webhook.
        """
        if not self.webhook_url:
            return

        # Format a human-readable message block (Compatible with Slack/Teams standard JSON)
        payload = {
            "text": f"🚨 *CRITICAL SECURITY ALERT: {state.get('label', 'UNKNOWN').upper()}* 🚨",
            "attachments": [
                {
                    "color": "#FF0000",
                    "fields": [
                        {"title": "Event ID", "value": state.get("event_id"), "short": True},
                        {"title": "Risk Score", "value": f"{state.get('risk_score')}/100", "short": True},
                        {"title": "AI Confidence", "value": f"{state.get('confidence')}", "short": True},
                        {"title": "Reasoning", "value": state.get("analysis_reasoning"), "short": False}
                    ],
                    "footer": "Autonomous Multi-Modal Analyst System"
                }
            ]
        }

        try:
            req = urllib.request.Request(self.webhook_url, method="POST")
            req.add_header('Content-Type', 'application/json')
            data = json.dumps(payload).encode('utf-8')
            
            # 2-second timeout. We never want a slow webhook to freeze the AI agent.
            with urllib.request.urlopen(req, data=data, timeout=2.0) as response:
                if response.status in [200, 204]:
                    log.info(f"Successfully dispatched alert webhook for event: {state.get('event_id')}")
                else:
                    log.error(f"Webhook rejected payload. Status: {response.status}")
                    
        except Exception as e:
            log.error(f"Failed to dispatch external alert: {e}")

# Global singleton to be used by the LangGraph node
alert_system = AlertManager()