"""Comprehensive Test Suite for Voice Deepfake & Cloning Impersonation Detection System.
Covers preprocessing, acoustic feature extraction, neural models, speaker verification,
risk policies, evaluation metrics, and edge-case audio resilience.
"""

import os
import io
import sys
import asyncio
import pytest
import numpy as np
import torch
import soundfile as sf
from httpx import ASGITransport, AsyncClient

# Ensure backend in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.config import settings
from app.audio.preprocessor import default_preprocessor, AudioPreprocessor
from app.audio.feature_extractor import default_feature_extractor, compute_lfcc
from app.audio.augmentation import default_augmenter
from app.models.registry import model_registry
from app.models.cnn_mfcc import ConvMFCCBaseline
from app.models.cnn_bilstm_attention import CNNBiLSTMAttention
from app.models.wav2vec2_classifier import Wav2Vec2Classifier
from app.models.speaker_verifier import default_speaker_verifier
from app.security_engine.risk_engine import risk_engine
from app.security_engine.temporal_aggregator import TemporalStreamAggregator
from app.evaluation.metrics import evaluator, compute_eer
from app.main import app

def api_call(method: str, path: str, **kwargs):
    async def _req():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            return await ac.request(method, path, **kwargs)
    return asyncio.run(_req())


# ==========================================
# 1. AUDIO PREPROCESSING TESTS
# ==========================================
def test_preprocessor_resampling_and_mono():
    sr_orig = 44100
    duration = 2.0
    # Stereo signal
    stereo_signal = np.random.randn(int(sr_orig * duration), 2).astype(np.float32)
    y, sr = default_preprocessor.load_audio(stereo_signal, sr=16000)
    assert y.ndim == 1, "Audio must be converted to 1D mono"
    assert sr == 16000, "Audio must be resampled to 16 kHz"


def test_preprocessor_padding_and_truncation():
    # Short audio
    short_wave = np.ones(8000, dtype=np.float32)
    padded = default_preprocessor.pad_or_truncate(short_wave, target_len=48000)
    assert len(padded) == 48000

    # Long audio
    long_wave = np.ones(96000, dtype=np.float32)
    truncated = default_preprocessor.pad_or_truncate(long_wave, target_len=48000)
    assert len(truncated) == 48000


def test_preprocessor_amplitude_normalization():
    loud_wave = np.ones(16000, dtype=np.float32) * 5.0
    norm_wave = default_preprocessor.normalize_amplitude(loud_wave)
    assert np.max(np.abs(norm_wave)) <= 1.0


# ==========================================
# 2. FEATURE EXTRACTION TESTS
# ==========================================
def test_feature_extractor_shapes():
    waveform = np.sin(2 * np.pi * 440 * np.linspace(0, 3, 48000)).astype(np.float32)
    inputs = default_feature_extractor.prepare_model_inputs(waveform)

    # Model A input: 3-channel MFCC (Static, Delta, Delta2)
    assert inputs["mfcc_3ch"].shape[0] == 3
    assert inputs["mfcc_3ch"].shape[1] == 40  # 40 coefficients
    assert inputs["mfcc_3ch"].ndim == 3

    # Model B input: Mel Spectrogram (1, 80, Time)
    assert inputs["mel_spectrogram"].shape[0] == 1
    assert inputs["mel_spectrogram"].shape[1] == 80  # 80 mel bands

    # LFCC
    assert inputs["lfcc"].shape[0] == 1
    assert inputs["lfcc"].shape[1] == 40


def test_forensic_features_scalar_bounds():
    waveform = np.random.randn(48000).astype(np.float32) * 0.1
    forensics = default_feature_extractor.extract_forensic_features(waveform)

    assert "spectral_centroid_mean" in forensics
    assert "spectral_bandwidth_mean" in forensics
    assert "lfcc_variance" in forensics
    assert "zero_crossing_rate_mean" in forensics
    assert forensics["duration_seconds"] == 3.0


# ==========================================
# 3. DATA AUGMENTATION TESTS
# ==========================================
def test_augmenter_noise_and_compression():
    waveform = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000)).astype(np.float32)
    noisy = default_augmenter.add_gaussian_noise(waveform, snr_db_range=(15, 20))
    assert not np.array_equal(waveform, noisy)
    assert len(noisy) == len(waveform)

    quantized = default_augmenter.simulate_codec_compression(waveform, bit_depth=8)
    assert len(quantized) == len(waveform)


# ==========================================
# 4. NEURAL NETWORK FORWARD & INFERENCE
# ==========================================
def test_model_a_forward():
    model = ConvMFCCBaseline(in_channels=3, num_classes=2)
    model.eval()
    dummy_input = torch.randn(2, 3, 40, 94)
    with torch.no_grad():
        logits = model(dummy_input)
        probs = model.predict_proba(dummy_input)
    assert logits.shape == (2, 2)
    assert probs.shape == (2, 2)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5)


def test_model_b_primary_forward_and_attention():
    model = CNNBiLSTMAttention(in_channels=1, num_classes=2)
    model.eval()
    dummy_input = torch.randn(2, 1, 80, 94)
    with torch.no_grad():
        logits, attn = model(dummy_input)
        probs, attn_p = model.predict_proba(dummy_input)
    assert logits.shape == (2, 2)
    assert attn.shape[0] == 2  # Attention across sequence
    assert probs.shape == (2, 2)


def test_model_c_wav2vec2_forward():
    model = Wav2Vec2Classifier(num_classes=2, embed_dim=256)
    model.eval()
    dummy_wave = torch.randn(2, 48000)
    with torch.no_grad():
        logits = model(dummy_wave)
        probs = model.predict_proba(dummy_wave)
    assert logits.shape == (2, 2)
    assert probs.shape == (2, 2)


# ==========================================
# 5. SPEAKER BIOMETRIC VERIFICATION (STAGE 2)
# ==========================================
def test_speaker_verification_isolation():
    # Test genuine voice attempting to authenticate as registered executive
    mock_feats = np.random.randn(40, 94).astype(np.float32)
    res_enrolled = default_speaker_verifier.verify_speaker(
        claimed_speaker_id="executive_ceo_01",
        acoustic_features=mock_feats,
        is_synthetic=False,
    )
    assert "biometric_match" in res_enrolled
    assert "authenticated" in res_enrolled

    # Test spoof voice attempting to authenticate as executive -> MUST REJECT!
    res_spoof = default_speaker_verifier.verify_speaker(
        claimed_speaker_id="executive_ceo_01",
        acoustic_features=mock_feats,
        is_synthetic=True,
    )
    assert res_spoof["authenticated"] is False
    assert res_spoof["security_status"] == "VOICE_CLONING_IMPERSONATION_ATTACK"


# ==========================================
# 6. RISK ENGINE POLICY ENFORCEMENT
# ==========================================
def test_risk_engine_policies():
    # Low risk
    r_low = risk_engine.evaluate_risk(prob_synthetic=0.15)
    assert r_low["risk_level"] == "LOW"
    assert r_low["recommended_action"] == "CONTINUE_MONITORING"
    assert r_low["requires_mfa"] is False

    # Medium risk
    r_med = risk_engine.evaluate_risk(prob_synthetic=0.50)
    assert r_med["risk_level"] == "MEDIUM"
    assert r_med["requires_mfa"] is True

    # High risk
    r_high = risk_engine.evaluate_risk(prob_synthetic=0.75)
    assert r_high["risk_level"] == "HIGH"
    assert r_high["hold_authentication"] is True

    # Critical risk
    r_crit = risk_engine.evaluate_risk(prob_synthetic=0.95)
    assert r_crit["risk_level"] == "CRITICAL"
    assert r_crit["reject_authentication"] is True


# ==========================================
# 7. TEMPORAL AGGREGATOR
# ==========================================
def test_temporal_aggregator():
    agg = TemporalStreamAggregator(window_size=5)
    # Feed 3 low spoof chunks
    agg.add_chunk(0.1, 0.9)
    agg.add_chunk(0.15, 0.85)
    state = agg.add_chunk(0.12, 0.88)
    assert state["aggregated_prob_synthetic"] < 0.25
    assert state["stability_score"] > 0.8


# ==========================================
# 8. EVALUATION METRICS & EER INTERPOLATION
# ==========================================
def test_comprehensive_metrics_and_eer():
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_scores = np.array([0.05, 0.12, 0.25, 0.35, 0.45, 0.60, 0.72, 0.85, 0.90, 0.98])

    metrics = evaluator.evaluate(y_true, y_scores)
    sm = metrics["summary_metrics"]

    assert sm["accuracy"] == 1.0
    assert sm["f1_score"] == 1.0
    assert sm["eer"] == 0.0
    assert sm["roc_auc"] == 1.0
    assert "brier_score" in sm
    assert "cohens_kappa" in sm


# ==========================================
# 9. EDGE CASES AUDIO TESTS
# ==========================================
def test_silent_audio():
    silent_wave = np.zeros(48000, dtype=np.float32)
    processed = default_preprocessor.process_pipeline(silent_wave)
    inputs = default_feature_extractor.prepare_model_inputs(processed)
    pred = model_registry.predict(inputs)
    assert "prob_synthetic" in pred


def test_very_short_audio():
    short_wave = np.random.randn(800).astype(np.float32)  # 50ms audio
    processed = default_preprocessor.process_pipeline(short_wave)
    assert len(processed) == 48000


def test_different_sample_rates():
    for sr in [8000, 22050, 44100, 48000]:
        t = np.linspace(0, 1, sr)
        audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        # Write to memory buffer as wav
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="WAV")
        buf.seek(0)
        loaded, target_sr = default_preprocessor.load_audio(buf)
        assert target_sr == 16000
        assert len(loaded) > 0


# ==========================================
# 10. FASTAPI API REST ENDPOINT TESTS
# ==========================================
def test_api_health_and_root():
    res = api_call("GET", "/")
    assert res.status_code == 200
    assert res.json()["status"] == "OPERATIONAL"

    h = api_call("GET", "/health")
    assert h.status_code == 200


def test_api_models_endpoint():
    res = api_call("GET", "/api/models")
    assert res.status_code == 200
    data = res.json()
    assert "models" in data
    assert len(data["models"]) >= 3


def test_api_dashboard_stats():
    res = api_call("GET", "/api/dashboard/stats")
    assert res.status_code == 200
    data = res.json()
    assert "overview" in data
    assert "risk_distribution" in data


def test_api_model_comparison():
    res = api_call("GET", "/api/models/comparison")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_api_audio_upload_and_analyze():
    # Synthesize test wav
    buf = io.BytesIO()
    audio = np.sin(2 * np.pi * 440 * np.linspace(0, 3, 48000)).astype(np.float32)
    sf.write(buf, audio, 16000, format="WAV")
    buf.seek(0)

    res = api_call(
        "POST",
        "/api/audio/analyze",
        files={"file": ("test_synthetic.wav", buf, "audio/wav")},
        data={"claimed_speaker_id": "executive_ceo_01"},
    )
    assert res.status_code == 200
    pred = res.json()
    assert "prediction_label" in pred
    assert "prob_synthetic" in pred
    assert "risk_level" in pred
    assert "forensic_features" in pred
    assert "speaker_verification" in pred
