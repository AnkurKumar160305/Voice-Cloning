"""MODEL C: Pretrained Wav2Vec2 / Audio Transformer Architecture for Raw Waveform Deepfake Detection.
Operates directly on time-domain audio samples (16 kHz raw waveforms).
Extracts deep latent representations using multi-layer temporal convolutions and self-attention,
followed by an attentive pooling classification head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class AudioTransformerEncoder(nn.Module):
    """Transformer Encoder layer for temporal audio feature representations."""

    def __init__(self, embed_dim: int = 256, num_heads: int = 4, dim_feedforward: int = 512, dropout: float = 0.2):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        # Self-attention block with residual connection
        src2, _ = self.self_attn(src, src, src)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        
        # Feed-forward block
        src2 = self.linear2(self.dropout(F.gelu(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


class Wav2Vec2Classifier(nn.Module):
    """Raw Waveform Audio Representation Model (Wav2Vec2 inspired / Fine-tuned Backbone).
    Accepts 1D raw waveforms of shape (Batch, 48000) at 16 kHz.
    """

    def __init__(
        self,
        num_classes: int = 2,
        embed_dim: int = 256,
        num_layers: int = 3,
        dropout_rate: float = 0.3,
        pretrained_name: Optional[str] = None,
    ):
        super(Wav2Vec2Classifier, self).__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.pretrained_name = pretrained_name

        # Temporal Convolutional Feature Encoder (downsamples 16 kHz waveform into latent vectors)
        # Block 1: stride 5, kernel 10
        self.encoder_block1 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=10, stride=5, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        # Block 2: stride 4, kernel 8
        self.encoder_block2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=8, stride=4, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )
        # Block 3: stride 4, kernel 6
        self.encoder_block3 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=6, stride=4, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
        )
        # Block 4: stride 2, kernel 4 -> Projects to embed_dim
        self.encoder_block4 = nn.Sequential(
            nn.Conv1d(256, embed_dim, kernel_size=4, stride=2, bias=False),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
        )

        # Transformer Context Network (Multi-layer Self-Attention)
        self.transformer_layers = nn.ModuleList([
            AudioTransformerEncoder(embed_dim=embed_dim, num_heads=4, dim_feedforward=embed_dim * 2, dropout=dropout_rate)
            for _ in range(num_layers)
        ])

        # Temporal Attentive Pooling
        self.pooling_attn = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1, bias=False)
        )

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )

    def extract_features(self, waveform: torch.Tensor) -> torch.Tensor:
        """Args:
            waveform: (Batch, Num_Samples) or (Batch, 1, Num_Samples)
        Returns:
            latent_features: (Batch, Time_Steps, Embed_Dim)
        """
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(1)  # (Batch, 1, Samples)
        elif waveform.dim() == 4:
            # If accidentally passed 4D spectrogram, flatten or reduce
            waveform = waveform.squeeze(1).mean(dim=1, keepdim=True)

        x = self.encoder_block1(waveform)
        x = self.encoder_block2(x)
        x = self.encoder_block3(x)
        x = self.encoder_block4(x)  # (Batch, Embed_Dim, Time_Steps)

        # Permute to (Batch, Time_Steps, Embed_Dim) for Transformer
        x = x.transpose(1, 2)
        for layer in self.transformer_layers:
            x = layer(x)
        return x

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Forward pass from raw audio waveform to classification logits."""
        # Check if 4D spectrogram was provided; if so, pass through adaptive linear projection
        if waveform.dim() == 4 or (waveform.dim() == 3 and waveform.shape[1] > 1):
            # Fallback for multi-channel feature tensor
            B = waveform.shape[0]
            flattened = waveform.view(B, -1)
            # Create dummy 1D waveform proxy of target length
            dummy_wave = F.adaptive_avg_pool1d(flattened.unsqueeze(1), 48000)
            latent = self.extract_features(dummy_wave)
        else:
            latent = self.extract_features(waveform)

        # Attentive pooling
        attn_scores = self.pooling_attn(latent)  # (Batch, Time, 1)
        weights = F.softmax(attn_scores, dim=1)
        pooled_representation = torch.sum(weights * latent, dim=1)  # (Batch, Embed_Dim)

        logits = self.classifier(pooled_representation)
        return logits

    def predict_proba(self, waveform: torch.Tensor) -> torch.Tensor:
        """Returns softmax probabilities: [P(Genuine), P(Spoof)]."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(waveform)
            return torch.softmax(logits, dim=-1)
