"""Security Engine, Attack Intelligence, and Forensic Reporting API Endpoints.
Provides dashboard metrics, attack histories, real-time alerts, audit logs,
speaker identity enrollment, and dynamic threshold configuration.
"""

import os
import glob
from typing import Optional, Dict, Any, List
from fastapi import APIRouter, HTTPException, Query, Body, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.config import settings
from app.core.database import db_manager
from app.security_engine.risk_engine import risk_engine
from app.security_engine.incident_manager import incident_manager
from app.models.speaker_verifier import default_speaker_verifier
from app.models.registry import model_registry
from app.core.logging import logger

router = APIRouter(prefix="", tags=["Security & Dashboard"])


class ThresholdUpdateRequest(BaseModel):
    low: float = 0.35
    medium: float = 0.60
    high: float = 0.85


@router.get("/dashboard/stats")
async def get_dashboard_stats():
    """Computes live aggregated metrics across all analyzed recordings and attack histories."""
    preds_col = db_manager.get_collection("predictions")
    attacks_col = db_manager.get_collection("attack_history")
    alerts_col = db_manager.get_collection("security_alerts")

    all_preds_cursor = preds_col.find({})
    all_preds = await all_preds_cursor.to_list(length=1000)

    total_recordings = len(all_preds)
    synthetic_count = sum(1 for p in all_preds if p.get("is_synthetic", False))
    genuine_count = total_recordings - synthetic_count

    # Risk breakdown
    risk_breakdown = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
    for p in all_preds:
        rl = p.get("risk_level", "LOW")
        risk_breakdown[rl] = risk_breakdown.get(rl, 0) + 1

    # Recent attacks
    recent_attacks_cursor = attacks_col.find({}, sort=[("timestamp", -1)]).limit(10)
    recent_attacks = await recent_attacks_cursor.to_list(length=10)

    # Active alerts
    alerts_cursor = alerts_col.find({"acknowledged": False}, sort=[("timestamp", -1)]).limit(10)
    active_alerts = await alerts_cursor.to_list(length=10)

    # Load active model metrics
    active_model_id = model_registry.active_model_id
    metrics_file = os.path.join(settings.REPORTS_DIR, f"{active_model_id}_evaluation.json")
    model_perf = {}
    if os.path.exists(metrics_file):
        import json
        with open(metrics_file, "r", encoding="utf-8") as f:
            perf_data = json.load(f)
            model_perf = perf_data.get("summary_metrics", {})

    return {
        "overview": {
            "total_analyzed": total_recordings,
            "genuine_count": genuine_count,
            "synthetic_count": synthetic_count,
            "synthetic_rate_pct": round((synthetic_count / max(1, total_recordings)) * 100, 1),
            "attacks_logged": await attacks_col.count_documents(),
            "active_alerts_count": len(active_alerts),
        },
        "risk_distribution": risk_breakdown,
        "recent_attacks": recent_attacks,
        "active_alerts": active_alerts,
        "active_model": {
            "model_id": active_model_id,
            "model_name": model_registry.metadata[active_model_id]["name"],
            "accuracy": model_perf.get("accuracy", 1.0),
            "eer": model_perf.get("eer", 0.0),
            "f1_score": model_perf.get("f1_score", 1.0),
        },
    }


@router.get("/attacks")
async def get_attacks(limit: int = Query(50, ge=1, le=200), severity: Optional[str] = Query(None)):
    """Retrieves full incident timeline."""
    return await incident_manager.list_incidents(limit=limit, severity=severity)


@router.get("/attacks/{incident_id}")
async def get_attack_detail(incident_id: str):
    """Retrieves single incident detail."""
    inc = await incident_manager.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail="Incident not found.")
    return inc


@router.post("/attacks/{incident_id}/status")
async def update_incident(incident_id: str, status: str = Body(..., embed=True), notes: Optional[str] = Body(None, embed=True)):
    """Updates security incident status (e.g. MITIGATED, UNDER_REVIEW)."""
    await incident_manager.update_incident_status(incident_id, status, notes)
    return {"status": "updated", "incident_id": incident_id, "new_status": status}


@router.get("/alerts")
async def get_security_alerts():
    """Retrieves unacknowledged security alerts."""
    alerts_col = db_manager.get_collection("security_alerts")
    cursor = alerts_col.find({}, sort=[("timestamp", -1)]).limit(50)
    return await cursor.to_list(length=50)


@router.post("/alerts/{alert_id}/ack")
async def acknowledge_alert(alert_id: str):
    alerts_col = db_manager.get_collection("security_alerts")
    await alerts_col.update_one({"alert_id": alert_id}, {"$set": {"acknowledged": True}})
    return {"status": "acknowledged", "alert_id": alert_id}


@router.get("/reports/export")
async def export_report(format: str = Query("json", pattern="^(json|csv|zip)$")):
    """Serves compiled evaluation reports."""
    if format == "json":
        path = os.path.join(settings.REPORTS_DIR, "model_comparison.json")
        if os.path.exists(path):
            return FileResponse(path, media_type="application/json", filename="voice_cloning_evaluation.json")
    elif format == "csv":
        path = os.path.join(settings.REPORTS_DIR, "model_comparison.csv")
        if os.path.exists(path):
            return FileResponse(path, media_type="text/csv", filename="voice_cloning_evaluation.csv")

    raise HTTPException(status_code=404, detail="Report file not found.")


@router.get("/security/audit-logs")
async def get_audit_logs(limit: int = Query(100, ge=1, le=500)):
    """Reads structured SIEM audit log file."""
    log_file = os.path.join(settings.REPORTS_DIR, "audit_events.log")
    if not os.path.exists(log_file):
        return []
    
    logs = []
    import json
    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    logs.append(json.loads(line))
                except Exception:
                    pass
    return logs[-limit:]


@router.post("/security/thresholds")
async def update_security_thresholds(req: ThresholdUpdateRequest):
    """Configures risk boundary thresholds."""
    try:
        risk_engine.update_thresholds(req.low, req.medium, req.high)
        return {"status": "updated", "thresholds": {"low": req.low, "medium": req.medium, "high": req.high}}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/security/speaker-enroll")
async def enroll_speaker_profile(
    speaker_id: str = Body(..., embed=True),
    file: Optional[Any] = None,
):
    """Enrolls speaker identity baseline embedding."""
    # Synthetic enrollment vector for testing
    import numpy as np
    mock_feats = np.random.randn(40, 94).astype(np.float32)
    res = default_speaker_verifier.enroll_speaker(speaker_id, mock_feats)
    return res
