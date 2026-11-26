"""Security Incident Management and Threat Logging.
Records high/critical deepfake attacks, tracks threat timelines, generates SIEM audit trails,
and manages human review workflow for held authentications.
"""

import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from app.core.database import db_manager
from app.core.logging import logger, log_audit_event


class IncidentManager:
    """Manages attack intelligence, security alerts, and forensic incident archives."""

    def __init__(self):
        pass

    async def log_incident(
        self,
        risk_evaluation: Dict[str, Any],
        model_prediction: Dict[str, Any],
        forensic_features: Dict[str, Any],
        client_ip: Optional[str] = None,
        claimed_identity: Optional[str] = None,
        audio_filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Creates a tracked cybersecurity incident in the attack_history and security_alerts collections."""
        incident_id = f"INC-{uuid.uuid4().hex[:8].upper()}"
        timestamp = datetime.now(timezone.utc).isoformat()
        
        severity = risk_evaluation["risk_level"]
        risk_score = risk_evaluation["risk_score"]

        incident_doc = {
            "_id": incident_id,
            "incident_id": incident_id,
            "timestamp": timestamp,
            "severity": severity,
            "risk_score": risk_score,
            "action_taken": risk_evaluation["recommended_action"],
            "model_id": model_prediction.get("model_id"),
            "prob_synthetic": model_prediction.get("prob_synthetic"),
            "confidence": model_prediction.get("confidence"),
            "claimed_identity": claimed_identity or "Unknown / Anonymous",
            "client_ip": client_ip or "127.0.0.1",
            "audio_filename": audio_filename or "stream_capture.wav",
            "risk_factors": risk_evaluation.get("risk_factors", []),
            "forensic_summary": {
                "spectral_centroid": forensic_features.get("spectral_centroid_mean"),
                "bandwidth": forensic_features.get("spectral_bandwidth_mean"),
                "lfcc_variance": forensic_features.get("lfcc_variance"),
                "duration": forensic_features.get("duration_seconds"),
            },
            "status": "OPEN",  # OPEN, UNDER_REVIEW, MITIGATED, FALSE_POSITIVE
            "resolution_notes": None,
        }

        # Store in attack_history
        attacks_col = db_manager.get_collection("attack_history")
        await attacks_col.insert_one(incident_doc)

        # If HIGH or CRITICAL, also register in security_alerts
        if severity in ["HIGH", "CRITICAL"]:
            alerts_col = db_manager.get_collection("security_alerts")
            alert_doc = {
                "alert_id": f"ALT-{uuid.uuid4().hex[:6].upper()}",
                "incident_id": incident_id,
                "timestamp": timestamp,
                "severity": severity,
                "title": f"Voice Cloning Impersonation Attempt ({severity})",
                "message": f"High confidence synthetic voice ({risk_score}% threat score) blocked.",
                "acknowledged": False,
            }
            await alerts_col.insert_one(alert_doc)

        # SIEM Audit record
        log_audit_event(
            event_type="THREAT_INCIDENT",
            action="ATTACK_RECORDED",
            status=severity,
            details={"incident_id": incident_id, "risk_score": risk_score},
            user_id=claimed_identity,
            ip_address=client_ip,
            risk_level=severity,
        )

        return incident_doc

    async def list_incidents(self, limit: int = 50, severity: Optional[str] = None) -> List[Dict[str, Any]]:
        attacks_col = db_manager.get_collection("attack_history")
        query = {}
        if severity:
            query["severity"] = severity
        cursor = attacks_col.find(query, sort=[("timestamp", -1)]).limit(limit)
        return await cursor.to_list(length=limit)

    async def get_incident(self, incident_id: str) -> Optional[Dict[str, Any]]:
        attacks_col = db_manager.get_collection("attack_history")
        return await attacks_col.find_one({"incident_id": incident_id})

    async def update_incident_status(self, incident_id: str, new_status: str, notes: Optional[str] = None):
        attacks_col = db_manager.get_collection("attack_history")
        await attacks_col.update_one(
            {"incident_id": incident_id},
            {"$set": {"status": new_status, "resolution_notes": notes, "updated_at": datetime.now(timezone.utc).isoformat()}}
        )


incident_manager = IncidentManager()
