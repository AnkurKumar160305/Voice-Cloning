"""Inference pipeline for VOICEGUARD AI.
Loads the trained MelSpectrogramCNN checkpoint, preprocesses audio into overlapping
2-second windows, aggregates window probabilities, and returns calibrated predictions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.config import CHECKPOINT_PATH, SAMPLE_RATE, UNCERTAIN_MARGIN
from src.model import MelSpectrogramCNN, load_model_checkpoint
from src.preprocessing import AudioSource, preprocess_for_inference


@dataclass
class PredictionResult:
    verdict: str  # "Genuine", "Synthetic", or "Uncertain"
    confidence: float  # Percentage 0..100
    genuine_prob: float  # 0..1
    synthetic_prob: float  # 0..1
    threshold: float
    num_windows: int
    duration_sec: float
    waveform: np.ndarray
    mel_spectrogram: np.ndarray
    sample_rate: int = SAMPLE_RATE


class VoiceGuardPredictor:
    """Wrapper around the single trained MelSpectrogramCNN for audio inference."""

    def __init__(self, checkpoint_path: Path = CHECKPOINT_PATH, device: Optional[str] = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model: MelSpectrogramCNN
        self.model, self.metadata = load_model_checkpoint(checkpoint_path, device=self.device)
        self.threshold = float(self.metadata.get("threshold", 0.5))

    @torch.no_grad()
    def predict(self, source: AudioSource, filename: str | None = None) -> PredictionResult:
        """Run window-aggregated CNN inference on an audio file or byte stream."""
        waveform, full_mel, mel_windows = preprocess_for_inference(source, filename=filename)

        batch = torch.from_numpy(np.stack(mel_windows, axis=0)).to(self.device)
        probs = self.model.predict_proba(batch)  # (num_windows, 2)
        avg_probs = probs.mean(dim=0).cpu().numpy()

        genuine_prob = float(avg_probs[0])
        synthetic_prob = float(avg_probs[1])

        if abs(synthetic_prob - self.threshold) <= UNCERTAIN_MARGIN:
            verdict = "Uncertain"
            confidence = max(genuine_prob, synthetic_prob) * 100.0
        elif synthetic_prob >= self.threshold:
            verdict = "Synthetic"
            confidence = synthetic_prob * 100.0
        else:
            verdict = "Genuine"
            confidence = genuine_prob * 100.0

        return PredictionResult(
            verdict=verdict,
            confidence=confidence,
            genuine_prob=genuine_prob,
            synthetic_prob=synthetic_prob,
            threshold=self.threshold,
            num_windows=len(mel_windows),
            duration_sec=len(waveform) / float(SAMPLE_RATE),
            waveform=waveform,
            mel_spectrogram=full_mel,
            sample_rate=SAMPLE_RATE,
        )
