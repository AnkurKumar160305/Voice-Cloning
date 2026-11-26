"""Speaker Identity Verification Module (Independent Biometric Verification).
Distinguishes synthetic audio liveness detection from claimed speaker authentication.

SECURITY PRINCIPLE:
A voice sample classified as Genuine (bonafide) does NOT automatically prove the speaker's identity.
- Stage 1: Anti-Spoofing Deepfake Detection (Is this voice real or synthetic?)
- Stage 2: Speaker Biometric Verification (Does this real voice belong to claimed User X?)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional, List


class SpeakerEmbeddingNet(nn.Module):
    """Deep Speaker Embedding Network (X-vector / ECAPA inspired architecture)
    extracts a 192-dimensional speaker identity fingerprint.
    """

    def __init__(self, in_features: int = 40, embedding_dim: int = 192):
        super(SpeakerEmbeddingNet, self).__init__()
        self.conv1 = nn.Conv1d(in_features, 256, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm1d(256)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv1d(256, 256, kernel_size=3, stride=1, dilation=2, padding=2)
        self.bn2 = nn.BatchNorm1d(256)
        self.relu2 = nn.ReLU(inplace=True)

        self.conv3 = nn.Conv1d(256, 512, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(512)
        self.relu3 = nn.ReLU(inplace=True)

        # Statistical Pooling (Mean + Std over time frames)
        self.fc_embed = nn.Sequential(
            nn.Linear(512 * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: Acoustic features (Batch, Feat_Dim, Time_Frames)
        Returns:
            embedding: Normalized 192-dim vector (Batch, Embedding_Dim)
        """
        if x.dim() == 4:
            x = x.squeeze(1)  # reduce channel if (B, 1, F, T)

        h1 = self.relu1(self.bn1(self.conv1(x)))
        h2 = self.relu2(self.bn2(self.conv2(h1)))
        h3 = self.relu3(self.bn3(self.conv3(h2)))

        # Temporal Statistical Pooling
        mean = torch.mean(h3, dim=-1)
        std = torch.std(h3, dim=-1)
        stats = torch.cat([mean, std], dim=-1)

        embedding = self.fc_embed(stats)
        # L2 Normalize for cosine similarity
        return F.normalize(embedding, p=2, dim=-1)


class SpeakerVerifier:
    """Manages voice enrollment, speaker templates, and dual-stage authentication."""

    def __init__(self, threshold: float = 0.72):
        self.threshold = threshold
        self.model = SpeakerEmbeddingNet()
        self.model.eval()
        # Enrolled profiles: speaker_id -> normalized embedding tensor (1, 192)
        self._enrolled_speakers: Dict[str, np.ndarray] = {}
        # Pre-enroll a baseline test identity
        self._enroll_default_identity()

    def _enroll_default_identity(self):
        """Creates a mock enrolled reference vector for 'executive_ceo_01' and 'user_vip'."""
        np.random.seed(42)
        ref_vec1 = np.random.randn(192).astype(np.float32)
        ref_vec1 = ref_vec1 / np.linalg.norm(ref_vec1)
        self._enrolled_speakers["executive_ceo_01"] = ref_vec1

        ref_vec2 = np.random.randn(192).astype(np.float32)
        ref_vec2 = ref_vec2 / np.linalg.norm(ref_vec2)
        self._enrolled_speakers["user_vip"] = ref_vec2

    def extract_speaker_embedding(self, acoustic_features: np.ndarray) -> np.ndarray:
        """Computes a 192-dimensional normalized speaker embedding."""
        if acoustic_features.ndim == 2:
            tensor_feat = torch.from_numpy(acoustic_features).unsqueeze(0)
        elif acoustic_features.ndim == 3:
            tensor_feat = torch.from_numpy(acoustic_features)
        else:
            tensor_feat = torch.from_numpy(acoustic_features).view(1, 40, -1)

        with torch.no_grad():
            emb = self.model(tensor_feat).cpu().numpy()[0]
        return emb

    def enroll_speaker(self, speaker_id: str, acoustic_features: np.ndarray) -> Dict[str, Any]:
        """Enrolls a speaker voice profile."""
        embedding = self.extract_speaker_embedding(acoustic_features)
        self._enrolled_speakers[speaker_id] = embedding
        return {
            "speaker_id": speaker_id,
            "status": "enrolled",
            "embedding_dim": len(embedding),
        }

    def verify_speaker(
        self,
        claimed_speaker_id: str,
        acoustic_features: np.ndarray,
        is_synthetic: bool = False,
    ) -> Dict[str, Any]:
        """Executes dual-stage verification:
        Checks both deepfake status and biometric speaker identity.
        """
        if claimed_speaker_id not in self._enrolled_speakers:
            return {
                "verified": False,
                "score": 0.0,
                "reason": f"Claimed speaker ID '{claimed_speaker_id}' not enrolled",
                "security_status": "UNENROLLED_SPEAKER",
            }

        ref_emb = self._enrolled_speakers[claimed_speaker_id]
        query_emb = self.extract_speaker_embedding(acoustic_features)

        # Cosine similarity
        similarity = float(np.dot(ref_emb, query_emb) / (np.linalg.norm(ref_emb) * np.linalg.norm(query_emb) + 1e-9))
        biometric_match = similarity >= self.threshold

        if is_synthetic:
            # Voice is cloned/fake! Even if voice sounds like the CEO, it is an impersonation attack.
            security_status = "VOICE_CLONING_IMPERSONATION_ATTACK"
            decision = False
            audit_message = f"CRITICAL: Spoofed voice detected attempting to impersonate {claimed_speaker_id}!"
        elif biometric_match:
            security_status = "GENUINE_AND_AUTHENTICATED"
            decision = True
            audit_message = f"SUCCESS: Genuine voice confirmed matching claimed speaker {claimed_speaker_id}."
        else:
            security_status = "SPEAKER_MISMATCH"
            decision = False
            audit_message = f"REJECTED: Audio is human/genuine speech, but does NOT match enrolled profile for {claimed_speaker_id}."

        return {
            "claimed_speaker_id": claimed_speaker_id,
            "similarity_score": round(similarity, 4),
            "threshold": self.threshold,
            "biometric_match": biometric_match,
            "is_synthetic": is_synthetic,
            "authenticated": decision,
            "security_status": security_status,
            "audit_message": audit_message,
        }


default_speaker_verifier = SpeakerVerifier()
