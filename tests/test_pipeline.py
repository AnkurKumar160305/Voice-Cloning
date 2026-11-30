"""Automated test suite for VOICEGUARD AI pipeline."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
import torch

from src.config import SAMPLE_RATE, WINDOW_SAMPLES
from src.dataset import AudioRecord, verify_no_speaker_leakage
from src.inference import VoiceGuardPredictor
from src.model import MelSpectrogramCNN, load_model_checkpoint
from src.preprocessing import (
    AudioValidationError,
    load_and_clean_audio,
    pad_or_truncate_zero,
    preprocess_for_inference,
    segment_audio,
)
from src.rag_agent import run_rag_pipeline
from src.security_policy import evaluate_security_policy


def _make_sine_wav_bytes(duration_sec: float = 1.5, sr: int = 16000, channels: int = 1, fmt: str = "WAV") -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    wave = 0.4 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    if channels == 2:
        wave = np.stack([wave, wave * 0.8], axis=1)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format=fmt)
    return buf.getvalue()


def test_valid_wav_and_flac_preprocessing():
    wav_bytes = _make_sine_wav_bytes(duration_sec=1.5, sr=16000, fmt="WAV")
    y_wav, sr_wav = load_and_clean_audio(wav_bytes, filename="test.wav")
    assert sr_wav == SAMPLE_RATE
    assert y_wav.ndim == 1
    assert np.isclose(np.max(np.abs(y_wav)), 1.0, atol=1e-4)

    flac_bytes = _make_sine_wav_bytes(duration_sec=1.5, sr=44100, channels=2, fmt="FLAC")
    y_flac, sr_flac = load_and_clean_audio(flac_bytes, filename="test.flac")
    assert sr_flac == SAMPLE_RATE
    assert y_flac.ndim == 1


def test_zero_padding_not_tiling():
    short = np.ones(8000, dtype=np.float32) * 0.5
    padded = pad_or_truncate_zero(short, WINDOW_SAMPLES)
    assert len(padded) == WINDOW_SAMPLES
    assert np.allclose(padded[:8000], 0.5)
    assert np.allclose(padded[8000:], 0.0)


def test_long_audio_segmentation():
    long_wave = np.ones(int(SAMPLE_RATE * 3.5), dtype=np.float32) * 0.25
    windows = segment_audio(long_wave)
    assert len(windows) >= 2
    assert all(len(w) == WINDOW_SAMPLES for w in windows)


def test_audio_validation_rejects_invalid_inputs():
    # Unsupported format
    with pytest.raises(AudioValidationError, match="Unsupported audio format"):
        load_and_clean_audio(b"dummy", filename="clip.ogg")

    # Corrupted bytes
    with pytest.raises(AudioValidationError, match="Failed to decode"):
        load_and_clean_audio(b"not-valid-audio-data", filename="corrupt.wav")

    # Silent audio
    buf = io.BytesIO()
    sf.write(buf, np.zeros(16000, dtype=np.float32), 16000, format="WAV")
    with pytest.raises(AudioValidationError, match="silent"):
        load_and_clean_audio(buf.getvalue(), filename="silent.wav")

    # Too short (< 0.25s)
    short_bytes = _make_sine_wav_bytes(duration_sec=0.1, sr=16000)
    with pytest.raises(AudioValidationError, match="too short"):
        load_and_clean_audio(short_bytes, filename="short.wav")


def test_cnn_model_and_missing_checkpoint(tmp_path: Path):
    model = MelSpectrogramCNN()
    x = torch.randn(2, 1, 128, 126)
    probs = model.predict_proba(x)
    assert probs.shape == (2, 2)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5)

    with pytest.raises(FileNotFoundError):
        load_model_checkpoint(tmp_path / "missing.pth")


def test_predictor_with_temp_checkpoint(tmp_path: Path):
    ckpt_path = tmp_path / "best_model.pth"
    model = MelSpectrogramCNN()
    torch.save({"model_state_dict": model.state_dict(), "threshold": 0.5}, ckpt_path)

    predictor = VoiceGuardPredictor(checkpoint_path=ckpt_path, device="cpu")
    wav_bytes = _make_sine_wav_bytes(duration_sec=2.6, sr=16000)
    res = predictor.predict(wav_bytes, filename="sample.wav")
    assert res.verdict in {"Genuine", "Synthetic", "Uncertain"}
    assert abs((res.genuine_prob + res.synthetic_prob) - 1.0) < 1e-4
    assert res.num_windows >= 2


def test_speaker_leakage_check():
    r_train = [AudioRecord("S1", "F1", "-", "bonafide", Path("a.flac"))]
    r_dev = [AudioRecord("S2", "F2", "-", "bonafide", Path("b.flac"))]
    r_eval = [AudioRecord("S3", "F3", "-", "spoof", Path("c.flac"))]
    verify_no_speaker_leakage(r_train, r_dev, r_eval)

    r_eval_leak = [AudioRecord("S1", "F3", "-", "spoof", Path("c.flac"))]
    with pytest.raises(RuntimeError, match="Speaker leakage"):
        verify_no_speaker_leakage(r_train, r_dev, r_eval_leak)


def test_security_policy_and_langgraph_fallback():
    pol_syn = evaluate_security_policy("Synthetic", 0.12, 0.88)
    assert "High" in pol_syn["risk_level"]
    assert "MFA" in pol_syn["recommended_verification"]
    assert "does not verify" in pol_syn["identity_disclaimer"]

    pol_gen = evaluate_security_policy("Genuine", 0.91, 0.09)
    assert "Low" in pol_gen["risk_level"]

    pol_unc = evaluate_security_policy("Uncertain", 0.48, 0.52)
    assert "Medium" in pol_unc["risk_level"]

    # Force fallback for both FAISS and Gemini to verify resilience
    with patch("src.rag_agent.is_faiss_available", return_value=False), patch(
        "src.rag_agent.GEMINI_API_KEY", ""
    ):
        state = run_rag_pipeline(
            verdict="Synthetic",
            confidence=89.0,
            genuine_prob=0.11,
            synthetic_prob=0.89,
            duration_sec=2.2,
            num_windows=2,
        )
        assert state["verdict"] == "Synthetic"
        assert state["explanation_mode"] == "fallback"
        assert "High" in state["risk_level"]
        assert len(state["explanation"]) > 20
