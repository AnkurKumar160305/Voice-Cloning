"""Structured Cybersecurity Audit Logging.
Tracks security events, attack attempts, model training, and access control logs.
"""

import logging
import json
from datetime import datetime, timezone
from typing import Any, Dict, Optional
import os


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as structured JSON for SIEM ingestion."""
    
    def format(self, record: logging.LogRecord) -> str:
        log_obj = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "line": record.lineno,
        }
        if hasattr(record, "security_event"):
            log_obj["security_event"] = getattr(record, "security_event")
        if hasattr(record, "user_id"):
            log_obj["user_id"] = getattr(record, "user_id")
        if hasattr(record, "ip_address"):
            log_obj["ip_address"] = getattr(record, "ip_address")
        if hasattr(record, "risk_level"):
            log_obj["risk_level"] = getattr(record, "risk_level")
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_obj)


def setup_logger(name: str = "VoiceShield") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(StructuredJsonFormatter())
        logger.addHandler(console_handler)
        
        # File handler
        log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "reports")
        os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.FileHandler(os.path.join(log_dir, "audit_events.log"), encoding="utf-8")
        file_handler.setFormatter(StructuredJsonFormatter())
        logger.addHandler(file_handler)
    return logger


logger = setup_logger()


def log_audit_event(
    event_type: str,
    action: str,
    status: str,
    details: Dict[str, Any],
    user_id: Optional[str] = None,
    ip_address: Optional[str] = None,
    risk_level: Optional[str] = None,
):
    """Helper to emit structured security audit records."""
    extra = {
        "security_event": {
            "event_type": event_type,
            "action": action,
            "status": status,
            "details": details,
        },
        "user_id": user_id,
        "ip_address": ip_address,
        "risk_level": risk_level,
    }
    logger.info(f"AUDIT_EVENT [{event_type}]: {action} ({status})", extra=extra)
