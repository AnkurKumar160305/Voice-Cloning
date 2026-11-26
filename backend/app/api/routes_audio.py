"""Audio Analysis API Endpoints.
Provides audio upload, single and batch deepfake analysis, feature extraction, and prediction retrieval.
"""

import os
import io
import time
import uuid
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query, Request
from pydantic import BaseModel

from app.config import settings
from app.audio.preprocessor import default_preprocessor
from app.audio.feature_extractor import default_feature_extractor
from app.models.registry import model_registry
from app.models.speaker_verifier import default_speaker_verifier
from app.security_engine.risk_engine import risk_engine
from app.security_engine.incident_manager import incident_manager
from app.core.database import db_manager
from app.core.logging import logger

router = APIRouter(prefix="/audio", tags=["Audio Analysis"])

ALLOWED_AUDIO_TYPES = [
    "audio/wav", "audio/x-wav", "audio/wave",
    "audio/mpeg", "audio/mp3",
    "audio/flac", "audio/x-flac",
    "audio/ogg", "application/ogg",
    "audio/webm",
]
MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB


class PredictionSummary(BaseModel):
    prediction_id: str
    filename: str
    prediction_label: str
    is_synthetic: bool
    prob_synthetic: float
    prob_genuine: float
    confidence: float
    risk_level: str
    risk_score: float
    recommended_action: str
    model_name: str
    created_at: str


@router.post("/upload")
async def upload_audio(file: UploadFile = File(...)):
    """Uploads an audio file for pending analysis and validates content-type and size."""
    if file.content_type not in ALLOWED_AUDIO_TYPES and not file.filename.lower().endswith((".wav", ".mp3", ".flac", ".ogg", ".webm")):
        raise HTTPException(status_code=400, detail=f"Unsupported audio format: {file.content_type}")

    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail=f"File exceeds maximum allowed size ({MAX_FILE_SIZE // (1024*1024)}MB)")

    upload_id = str(uuid.uuid4())
    temp_path = os.path.join(settings.STORAGE_DIR, f"temp_{upload_id}_{file.filename}")
    with open(temp_path, "wb") as f:
        f.write(content)

    return {
        "upload_id": upload_id,
        "filename": file.filename,
        "size_bytes": len(content),
        "content_type": file.content_type,
        "status": "uploaded",
    }


@router.post("/analyze")
async def analyze_audio(
    request: Request,
    file: UploadFile = File(...),
    model_id: Optional[str] = Form(None),
    claimed_speaker_id: Optional[str] = Form(None),
):
    """Executes full deep learning deepfake analysis, acoustic forensics, and cybersecurity risk scoring."""
    start_time = time.time()
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty audio file provided.")
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File exceeds 25MB limit.")

    # 1. Preprocessing Pipeline
    try:
        waveform = default_preprocessor.process_pipeline(content)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Audio decoding and preprocessing failed: {str(e)}")

    # 2. Extract Acoustic Features & Forensics
    forensic_feats = default_feature_extractor.extract_forensic_features(waveform)
    model_inputs = default_feature_extractor.prepare_model_inputs(waveform)

    # 3. Model Inference
    target_model_id = model_id or model_registry.active_model_id
    try:
        t_infer_start = time.time()
        prediction = model_registry.predict(model_inputs, model_id=target_model_id)
        inference_latency_ms = round((time.time() - t_infer_start) * 1000, 2)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference execution failed: {str(e)}")

    # 4. Optional Dual-Stage Speaker Biometric Verification
    speaker_verification = None
    if claimed_speaker_id:
        mfcc_feats = model_inputs["mfcc_3ch"]
        speaker_verification = default_speaker_verifier.verify_speaker(
            claimed_speaker_id=claimed_speaker_id,
            acoustic_features=mfcc_feats,
            is_synthetic=prediction["is_synthetic"],
        )

    # 5. Risk Engine Evaluation
    risk_eval = risk_engine.evaluate_risk(
        prob_synthetic=prediction["prob_synthetic"],
        acoustic_features=forensic_feats,
        speaker_verification_result=speaker_verification,
    )

    # 6. Incident Recording if High or Critical
    client_ip = request.client.host if request.client else "127.0.0.1"
    incident_record = None
    if risk_eval["risk_level"] in ["HIGH", "CRITICAL"]:
        incident_record = await incident_manager.log_incident(
            risk_evaluation=risk_eval,
            model_prediction=prediction,
            forensic_features=forensic_feats,
            client_ip=client_ip,
            claimed_identity=claimed_speaker_id,
            audio_filename=file.filename,
        )

    # 7. Persistence to Database
    pred_id = f"PRED-{uuid.uuid4().hex[:10].upper()}"
    total_time_ms = round((time.time() - start_time) * 1000, 2)

    record = {
        "_id": pred_id,
        "prediction_id": pred_id,
        "filename": file.filename,
        "prediction_label": prediction["prediction_label"],
        "is_synthetic": prediction["is_synthetic"],
        "prob_synthetic": prediction["prob_synthetic"],
        "prob_genuine": prediction["prob_genuine"],
        "confidence": prediction["confidence"],
        "model_id": target_model_id,
        "model_name": prediction["model_name"],
        "risk_level": risk_eval["risk_level"],
        "risk_score": risk_eval["risk_score"],
        "recommended_action": risk_eval["recommended_action"],
        "risk_evaluation": risk_eval,
        "forensic_features": forensic_feats,
        "speaker_verification": speaker_verification,
        "attention_weights": prediction.get("attention_weights"),
        "latency_ms": {
            "inference_ms": inference_latency_ms,
            "total_pipeline_ms": total_time_ms,
        },
        "incident_id": incident_record["incident_id"] if incident_record else None,
        "client_ip": client_ip,
    }

    preds_col = db_manager.get_collection("predictions")
    await preds_col.insert_one(record)

    # Also log to audio_analysis collection for forensics archive
    analysis_col = db_manager.get_collection("audio_analysis")
    await analysis_col.insert_one({
        "prediction_id": pred_id,
        "filename": file.filename,
        "duration_seconds": forensic_feats["duration_seconds"],
        "peak_amplitude": forensic_feats["peak_amplitude"],
        "spectral_centroid_mean": forensic_feats["spectral_centroid_mean"],
        "spectral_bandwidth_mean": forensic_feats["spectral_bandwidth_mean"],
        "lfcc_variance": forensic_feats["lfcc_variance"],
        "zero_crossing_rate_mean": forensic_feats["zero_crossing_rate_mean"],
    })

    return record


@router.post("/analyze-batch")
async def analyze_batch(
    request: Request,
    files: List[UploadFile] = File(...),
    model_id: Optional[str] = Form(None),
):
    """Batched analysis for multiple files."""
    results = []
    total_synthetic = 0
    total_genuine = 0

    for file in files:
        try:
            content = await file.read()
            waveform = default_preprocessor.process_pipeline(content)
            feats = default_feature_extractor.extract_forensic_features(waveform)
            inputs = default_feature_extractor.prepare_model_inputs(waveform)
            pred = model_registry.predict(inputs, model_id=model_id)
            risk = risk_engine.evaluate_risk(pred["prob_synthetic"], acoustic_features=feats)

            if pred["is_synthetic"]:
                total_synthetic += 1
            else:
                total_genuine += 1

            results.append({
                "filename": file.filename,
                "prediction_label": pred["prediction_label"],
                "is_synthetic": pred["is_synthetic"],
                "prob_synthetic": pred["prob_synthetic"],
                "prob_genuine": pred["prob_genuine"],
                "confidence": pred["confidence"],
                "risk_level": risk["risk_level"],
                "recommended_action": risk["recommended_action"],
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e),
                "is_synthetic": False,
            })

    return {
        "batch_size": len(files),
        "total_synthetic": total_synthetic,
        "total_genuine": total_genuine,
        "synthetic_ratio": round(total_synthetic / max(1, len(files)), 4),
        "results": results,
    }


@router.get("/predictions")
async def list_predictions(
    limit: int = Query(50, ge=1, le=200),
    is_synthetic: Optional[bool] = Query(None),
    risk_level: Optional[str] = Query(None),
):
    """Retrieves paginated prediction audit history."""
    preds_col = db_manager.get_collection("predictions")
    query = {}
    if is_synthetic is not None:
        query["is_synthetic"] = is_synthetic
    if risk_level is not None:
        query["risk_level"] = risk_level

    cursor = preds_col.find(query, sort=[("created_at", -1)]).limit(limit)
    items = await cursor.to_list(length=limit)
    return {"total": len(items), "items": items}


@router.get("/predictions/{prediction_id}")
async def get_prediction_detail(prediction_id: str):
    """Retrieves single forensic prediction record by ID."""
    preds_col = db_manager.get_collection("predictions")
    item = await preds_col.find_one({"prediction_id": prediction_id})
    if not item:
        raise HTTPException(status_code=404, detail=f"Prediction '{prediction_id}' not found.")
    return item
