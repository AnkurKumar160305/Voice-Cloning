"""MODEL A: Baseline CNN + MFCC Architecture for Audio Deepfake Detection.
Features:
- Conv2d blocks with BatchNorm2d, ReLU, MaxPool2d, Dropout2d
- AdaptiveAvgPool2d to support variable duration audio
- Dense classification head for binary prediction (0: Genuine, 1: Spoof/Synthetic)
"""

import torch
import torch.nn as nn
from typing import Dict, Any


class ConvMFCCBaseline(nn.Module):
    """Convolutional Neural Network baseline trained on 3-channel MFCC features (Static, Delta, Delta2)."""

    def __init__(self, in_channels: int = 3, num_classes: int = 2, dropout_rate: float = 0.3):
        super(ConvMFCCBaseline, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        # Block 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_rate * 0.5),
        )

        # Block 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_rate * 0.7),
        )

        # Block 3
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_rate),
        )

        # Block 4
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Dropout2d(p=dropout_rate),
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: Tensor of shape (Batch, in_channels, n_mfcc, time_frames)
        Returns:
            Logits of shape (Batch, 2)
        """
        if x.dim() == 3:
            # If shape is (B, Freq, Time), add channel dim
            x = x.unsqueeze(1)
        
        # If model expects 3 channels but input has 1, repeat channels
        if x.shape[1] == 1 and self.in_channels == 3:
            x = x.repeat(1, 3, 1, 1)

        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        out = self.conv4(out)
        logits = self.classifier(out)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns softmax probabilities: [P(Genuine), P(Spoof)]."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=-1)
