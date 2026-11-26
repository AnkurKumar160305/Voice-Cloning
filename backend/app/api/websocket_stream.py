"""WebSocket Real-Time Audio Streaming & Live Inference Service.
Implements continuous sliding-window audio detection for live microphone streams.
Calculates window probabilities, temporal smoothed risk scores, and latency benchmarks.
"""

import time
import json
import base64
import numpy as np
from datetime import datetime, timezone
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.config import settings
from app.audio.preprocessor import default_preprocessor
from app.audio.feature_extractor import default_feature_extractor
from app.models.registry import model_registry
from app.security_engine.risk_engine import risk_engine
from app.security_engine.temporal_aggregator import TemporalStreamAggregator
from app.core.logging import logger

router = APIRouter(tags=["Real-Time Audio Stream"])


@router.websocket("/ws/audio-stream")
async def websocket_audio_stream(websocket: WebSocket):
    """Real-time bi-directional WebSocket audio analysis endpoint."""
    await websocket.accept()
    logger.info("Real-time WebSocket client connected.")

    # Instantiate per-session temporal aggregator
    aggregator = TemporalStreamAggregator(
        window_size=settings.STREAM_WINDOW_SIZE,
        ema_alpha=0.35,
    )

    try:
        while True:
            # Receive audio chunk: either binary float32/pcm or JSON message
            message = await websocket.receive()

            t_recv = time.time()
            raw_audio_bytes = None
            client_timestamp = None

            if "bytes" in message and message["bytes"]:
                raw_audio_bytes = message["bytes"]
            elif "text" in message and message["text"]:
                try:
                    payload = json.loads(message["text"])
                    if payload.get("type") == "reset":
                        aggregator.reset()
                        await websocket.send_text(json.dumps({"type": "reset_ack", "status": "stream_cleared"}))
                        continue
                    if "audio_base64" in payload:
                        raw_audio_bytes = base64.b64decode(payload["audio_base64"])
                    client_timestamp = payload.get("timestamp")
                except Exception as e:
                    logger.warning(f"Malformed JSON on audio stream: {e}")
                    continue

            if not raw_audio_bytes:
                continue

            # 1. Decode & Preprocess Audio Chunk
            t_preprocess_start = time.time()
            try:
                # Convert bytes to float32 numpy array
                # If client sends Float32Array from Web Audio API AudioWorklet
                if len(raw_audio_bytes) % 4 == 0:
                    y_chunk = np.frombuffer(raw_audio_bytes, dtype=np.float32)
                else:
                    y_chunk, _ = default_preprocessor.load_audio(raw_audio_bytes)

                # Ensure non-empty
                if len(y_chunk) == 0:
                    continue

                # Energy check to skip background silence
                rms_energy = float(np.sqrt(np.mean(y_chunk**2) + 1e-9))
                peak_amp = float(np.max(np.abs(y_chunk)))

                # Pad or truncate to model standard length (48,000 samples)
                y_padded = default_preprocessor.pad_or_truncate(y_chunk, settings.TARGET_NUM_SAMPLES)
                t_preprocess_ms = round((time.time() - t_preprocess_start) * 1000, 2)

                # 2. Extract Features & Run Active Model
                t_infer_start = time.time()
                inputs = default_feature_extractor.prepare_model_inputs(y_padded)
                pred = model_registry.predict(inputs)
                t_infer_ms = round((time.time() - t_infer_start) * 1000, 2)

                raw_prob_synthetic = pred["prob_synthetic"]
                raw_prob_genuine = pred["prob_genuine"]

                # 3. Temporal Sliding Window Aggregation
                agg = aggregator.add_chunk(
                    prob_synthetic=raw_prob_synthetic,
                    prob_genuine=raw_prob_genuine,
                    metadata={"rms": rms_energy},
                )

                # 4. Dynamic Risk Policy Evaluation
                risk = risk_engine.evaluate_risk(prob_synthetic=agg["aggregated_prob_synthetic"])

                # 5. Measure Latencies
                total_latency_ms = round((time.time() - t_recv) * 1000, 2)

                # Formulate real-time broadcast payload
                response = {
                    "type": "audio_inference",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "client_timestamp": client_timestamp,
                    "model_id": pred["model_id"],
                    "model_name": pred["model_name"],
                    "raw_probabilities": {
                        "synthetic": raw_prob_synthetic,
                        "genuine": raw_prob_genuine,
                    },
                    "aggregated_probabilities": {
                        "synthetic": agg["aggregated_prob_synthetic"],
                        "genuine": agg["aggregated_prob_genuine"],
                    },
                    "prediction_label": "SYNTHETIC" if agg["is_aggregated_spoof"] else "GENUINE",
                    "confidence": max(agg["aggregated_prob_synthetic"], agg["aggregated_prob_genuine"]),
                    "stability_score": agg["stability_score"],
                    "risk_analysis": {
                        "risk_level": risk["risk_level"],
                        "risk_score": risk["risk_score"],
                        "recommended_action": risk["recommended_action"],
                        "description": risk["description"],
                    },
                    "audio_activity": {
                        "rms_energy": round(rms_energy, 4),
                        "peak_amplitude": round(peak_amp, 4),
                        "is_speech_active": rms_energy > 0.01,
                    },
                    "latency_metrics": {
                        "preprocessing_ms": t_preprocess_ms,
                        "inference_ms": t_infer_ms,
                        "end_to_end_latency_ms": total_latency_ms,
                    },
                    "alert": {
                        "is_triggered": risk["risk_level"] in ["HIGH", "CRITICAL"],
                        "level": risk["risk_level"],
                        "message": f"Suspicious Voice Impersonation Pattern ({risk['risk_score']}%)",
                    } if risk["risk_level"] in ["HIGH", "CRITICAL"] else None,
                }

                await websocket.send_text(json.dumps(response))

            except Exception as e:
                logger.error(f"Error processing streaming chunk: {e}")
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "error": str(e),
                }))

    except WebSocketDisconnect:
        logger.info("Real-time WebSocket client disconnected.")
    except Exception as e:
        logger.error(f"WebSocket session terminated: {e}")
