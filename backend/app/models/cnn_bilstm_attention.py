"""MODEL B: Proposed Primary Architecture - CNN + BiLSTM + Attention.
Designed for state-of-the-art voice deepfake detection.
Combines:
1. Multi-scale 2D Convolution front-end for localized time-frequency spectral representations
2. Bidirectional Long Short-Term Memory (BiLSTM) for capturing bidirectional phonetic transitions
3. Self-Attention Pooling mechanism to automatically focus on spoofing artifacts and phase discrepancies
4. Dense classification layers with residual dropout
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Any


class TemporalAttention(nn.Module):
    """Bahdanau / Self-Attention mechanism over temporal LSTM hidden states."""

    def __init__(self, hidden_dim: int):
        super(TemporalAttention, self).__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False)
        )

    def forward(self, rnn_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Args:
            rnn_out: Tensor of shape (Batch, Seq_Len, Hidden_Dim)
        Returns:
            context_vector: (Batch, Hidden_Dim)
            attn_weights: (Batch, Seq_Len)
        """
        # (Batch, Seq_Len, 1)
        scores = self.attn(rnn_out)
        attn_weights = F.softmax(scores, dim=1)
        # Weighted sum: (Batch, Hidden_Dim)
        context = torch.sum(attn_weights * rnn_out, dim=1)
        return context, attn_weights.squeeze(-1)


class CNNBiLSTMAttention(nn.Module):
    """Proposed Primary Architecture for Voice Cloning Impersonation Detection."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        lstm_hidden_dim: int = 128,
        lstm_num_layers: int = 2,
        dropout_rate: float = 0.35,
    ):
        super(CNNBiLSTMAttention, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.lstm_hidden_dim = lstm_hidden_dim

        # 2D CNN Spectral Feature Extractor
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=(3, 3), stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Dropout2d(dropout_rate * 0.5),
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(3, 3), stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Dropout2d(dropout_rate * 0.6),
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(3, 3), stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(2, 1)),  # pool frequency only, preserve temporal resolution
            nn.Dropout2d(dropout_rate * 0.7),
        )

        # BiLSTM Layer
        # Input to BiLSTM will be (Batch, Time, Freq_dim * Channels)
        # We will compute dynamically in forward or use projection
        self.rnn_projection = nn.LazyLinear(lstm_hidden_dim)
        
        self.bilstm = nn.LSTM(
            input_size=lstm_hidden_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if lstm_num_layers > 1 else 0.0,
        )

        # Self-Attention Pooling (hidden_size * 2 because bidirectional)
        self.attention = TemporalAttention(hidden_dim=lstm_hidden_dim * 2)

        # Classification Head
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden_dim * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Args:
            x: Input tensor, either (Batch, Time, Freq), (Batch, 1, Freq, Time), or (Batch, C, Freq, Time)
        Returns:
            logits: (Batch, 2)
            attn_weights: (Batch, Time_Frames)
        """
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.shape[1] > self.in_channels:
            x = x[:, : self.in_channels, :, :]

        # CNN Feature Extraction: (B, C, F, T) -> (B, 128, F', T')
        c1 = self.conv1(x)
        c2 = self.conv2(c1)
        c3 = self.conv3(c2)

        # Reshape for Temporal Sequence: (B, T', Channels * F')
        B, C, F_dim, T_dim = c3.shape
        c_transposed = c3.permute(0, 3, 1, 2).contiguous()  # (B, T', C, F')
        seq_input = c_transposed.view(B, T_dim, C * F_dim)  # (B, T', C*F')

        # Project and feed to BiLSTM
        projected = self.rnn_projection(seq_input)
        lstm_out, _ = self.bilstm(projected)  # (B, T', 2 * lstm_hidden_dim)

        # Attention pooling across time
        context_vector, attn_weights = self.attention(lstm_out)  # (B, 2 * lstm_hidden_dim)

        # Classification
        logits = self.fc(context_vector)
        return logits, attn_weights

    def predict_proba(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns softmax probabilities and temporal attention weights."""
        self.eval()
        with torch.no_grad():
            logits, attn_weights = self.forward(x)
            return torch.softmax(logits, dim=-1), attn_weights
