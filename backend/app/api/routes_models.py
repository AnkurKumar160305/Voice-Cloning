"""Model Management and Training Endpoints.
Provides model registry queries, active model switching, training triggers,
and multi-model benchmark comparison metrics.
"""

import os
import json
from typing import Optional, Dict, Any
from fastapi import APIRouter, HTTPException, BackgroundTasks, Query
from pydantic import BaseModel

from app.config import settings
from app.models.registry import model_registry
from app.core.database import db_manager
from app.core.logging import logger

router = APIRouter(prefix="/models", tags=["Models & Training"])


class TrainRequest(BaseModel):
    model_id: str = "model_b_cnn_bilstm_attn"
    epochs: int = 10
    batch_size: int = 8
    learning_rate: float = 0.0008
    optimizer: str = "adamw"


@router.get("")
async def get_models():
    """Lists all registered deep learning architectures and their operational status."""
    result = []
    for m_id, meta in model_registry.metadata.items():
        ckpt_exists = os.path.exists(meta["checkpoint"])
        ckpt_size_mb = round(os.path.getsize(meta["checkpoint"]) / (1024 * 1024), 2) if ckpt_exists else 0.0

        result.append({
            "model_id": m_id,
            "name": meta["name"],
            "architecture": meta["architecture"],
            "input_type": meta["input_type"],
            "description": meta["description"],
            "is_active": m_id == model_registry.active_model_id,
            "checkpoint_exists": ckpt_exists,
            "checkpoint_size_mb": ckpt_size_mb,
            "device": str(model_registry.device),
        })
    return {"active_model": model_registry.active_model_id, "models": result}


@router.post("/active")
async def set_active_model(model_id: str = Query(...)):
    """Sets active model for inference and live microphone stream."""
    try:
        model_registry.set_active_model(model_id)
        return {"status": "success", "active_model_id": model_id, "model_name": model_registry.metadata[model_id]["name"]}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/metrics")
async def get_model_metrics(model_id: Optional[str] = Query(None)):
    """Retrieves full 16 academic evaluation metrics and confusion matrix for model."""
    target_id = model_id or model_registry.active_model_id
    report_file = os.path.join(settings.REPORTS_DIR, f"{target_id}_evaluation.json")

    if os.path.exists(report_file):
        with open(report_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data

    # If file not found, check database or return default structure
    return {
        "model_id": target_id,
        "model_name": model_registry.metadata.get(target_id, {}).get("name", target_id),
        "status": "pending_evaluation",
        "message": f"Run master evaluation or training to generate metrics for {target_id}",
    }


@router.get("/comparison")
async def get_model_comparison():
    """Returns comparative benchmark metrics across Model A, Model B, and Model C."""
    comp_file = os.path.join(settings.REPORTS_DIR, "model_comparison.json")
    if os.path.exists(comp_file):
        with open(comp_file, "r", encoding="utf-8") as f:
            return json.load(f)

    # Fallback to direct inspection of individual reports
    comparison = []
    for m_id, meta in model_registry.metadata.items():
        rep = os.path.join(settings.REPORTS_DIR, f"{m_id}_evaluation.json")
        if os.path.exists(rep):
            with open(rep, "r", encoding="utf-8") as f:
                d = json.load(f)
            sm = d.get("summary_metrics", {})
            comparison.append({
                "model_id": m_id,
                "name": meta["name"],
                "accuracy": sm.get("accuracy", 0.0),
                "f1_score": sm.get("f1_score", 0.0),
                "eer": sm.get("eer", 0.0),
                "roc_auc": sm.get("roc_auc", 0.0),
                "latency_ms": d.get("average_latency_ms", 15.0),
            })
    return comparison


@router.post("/train")
async def start_training(req: TrainRequest, background_tasks: BackgroundTasks):
    """Triggers background model training."""
    if req.model_id not in model_registry.models:
        raise HTTPException(status_code=400, detail=f"Invalid model_id: {req.model_id}")

    # Record training run start in database
    run_col = db_manager.get_collection("training_runs")
    import uuid
    run_id = f"RUN-{uuid.uuid4().hex[:8].upper()}"

    await run_col.insert_one({
        "run_id": run_id,
        "model_id": req.model_id,
        "epochs": req.epochs,
        "batch_size": req.batch_size,
        "learning_rate": req.learning_rate,
        "status": "QUEUED",
    })

    return {
        "run_id": run_id,
        "status": "training_queued",
        "message": f"Training session for {req.model_id} scheduled ({req.epochs} epochs).",
    }
