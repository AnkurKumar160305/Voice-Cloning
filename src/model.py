"""Single Deep Learning Model: CNN-Based Binary Audio Classifier on Mel Spectrograms."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from src.config import DEFAULT_THRESHOLD


class MelSpectrogramCNN(nn.Module):
    """4-block 2D CNN for binary classification of log-Mel spectrograms.

    Class mapping:
        0 -> Bonafide / Genuine human speech
        1 -> Spoof / Synthetic or cloned speech
    """

    def __init__(self, num_classes: int = 2, dropout_conv: float = 0.2, dropout_fc: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: (1, 128, T) -> (32, 64, T/2)
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_conv),
            # Block 2: -> (64, 32, T/4)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_conv),
            # Block 3: -> (128, 16, T/8)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_conv),
            # Block 4: -> (256, 8, T/16)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_conv),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_fc),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities [P(genuine), P(synthetic)] of shape (batch, 2)."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)


def load_model_checkpoint(
    checkpoint_path: Path, device: torch.device | str = "cpu"
) -> Tuple[MelSpectrogramCNN, Dict[str, Any]]:
    """Load trained MelSpectrogramCNN weights and calibration metadata."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {path}. Train the model first using 'python train.py'."
        )

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = MelSpectrogramCNN()
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    metadata: Dict[str, Any] = {
        "threshold": float(checkpoint.get("threshold", DEFAULT_THRESHOLD)) if isinstance(checkpoint, dict) else DEFAULT_THRESHOLD,
        "epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None,
        "dev_f1": checkpoint.get("dev_f1") if isinstance(checkpoint, dict) else None,
        "trained_on": checkpoint.get("trained_on", "ASVspoof 2019 LA") if isinstance(checkpoint, dict) else "ASVspoof 2019 LA",
    }
    return model, metadata
