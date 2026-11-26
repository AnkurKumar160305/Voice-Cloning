"""Model Registry and Dynamic Inference Engine.
Handles model lifecycle, GPU/CPU hardware selection, checkpoint loading,
and routing inputs across Model A (CNN+MFCC), Model B (CNN+BiLSTM+Attention), and Model C (Wav2Vec2).
"""

import os
import torch
import numpy as np
from typing import Dict, Any, Optional, Tuple
from app.config import settings
from app.core.logging import logger
from app.models.cnn_mfcc import ConvMFCCBaseline
from app.models.cnn_bilstm_attention import CNNBiLSTMAttention
from app.models.wav2vec2_classifier import Wav2Vec2Classifier


class ModelRegistry:
    """Central registry and inference coordinator for deep learning models."""

    def __init__(self, checkpoints_dir: str = settings.CHECKPOINTS_DIR):
        self.checkpoints_dir = checkpoints_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models: Dict[str, torch.nn.Module] = {}
        self.active_model_id: str = "model_b_cnn_bilstm_attn"  # Proposed Primary Model
        
        self.metadata = {
            "model_a_cnn_mfcc": {
                "name": "Model A: Baseline CNN + MFCC",
                "architecture": "4-Layer Conv2D + BatchNorm + Dropout + Dense",
                "input_type": "mfcc_3ch",
                "description": "Baseline acoustic model trained on static, delta, and delta-delta MFCC features.",
                "checkpoint": os.path.join(self.checkpoints_dir, "model_a_cnn_mfcc.pt"),
            },
            "model_b_cnn_bilstm_attn": {
                "name": "Model B: CNN + BiLSTM + Attention (Proposed Primary)",
                "architecture": "Multi-scale 2D CNN + 2-layer BiLSTM + Self-Attention Pooling",
                "input_type": "mel_spectrogram",
                "description": "Proposed primary model capturing spectral deepfake patterns and temporal phonetic dependencies.",
                "checkpoint": os.path.join(self.checkpoints_dir, "model_b_cnn_bilstm_attn.pt"),
            },
            "model_c_wav2vec2": {
                "name": "Model C: Wav2Vec2 / Audio Transformer",
                "architecture": "Temporal Conv Encoder + Multi-Head Self-Attention Transformer + Attentive Head",
                "input_type": "raw_waveform",
                "description": "Direct time-domain representation learning for raw 16kHz speech waveforms.",
                "checkpoint": os.path.join(self.checkpoints_dir, "model_c_wav2vec2.pt"),
            },
        }

        self._initialize_models()

    def _initialize_models(self):
        """Instantiates all 3 model architectures and attempts to load checkpoints."""
        logger.info(f"Initializing deep learning models on target hardware: {self.device}")

        # Model A
        model_a = ConvMFCCBaseline(in_channels=3, num_classes=2).to(self.device)
        self.models["model_a_cnn_mfcc"] = model_a

        # Model B
        model_b = CNNBiLSTMAttention(in_channels=1, num_classes=2).to(self.device)
        model_b.eval()
        dummy_mel = torch.zeros(2, 1, 80, 94).to(self.device)
        model_b(dummy_mel)
        self.models["model_b_cnn_bilstm_attn"] = model_b

        # Model C
        model_c = Wav2Vec2Classifier(num_classes=2, embed_dim=256).to(self.device)
        self.models["model_c_wav2vec2"] = model_c

        # Load weights if checkpoints exist
        for m_id, meta in self.metadata.items():
            ckpt_path = meta["checkpoint"]
            if os.path.exists(ckpt_path):
                self.load_checkpoint(m_id, ckpt_path)

    def load_checkpoint(self, model_id: str, checkpoint_path: str):
        """Loads state_dict from a .pt file."""
        if model_id not in self.models:
            raise ValueError(f"Unknown model_id '{model_id}'")
        try:
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            state_dict = ckpt.get("model_state_dict", ckpt)
            self.models[model_id].load_state_dict(state_dict)
            self.models[model_id].eval()
            logger.info(f"Successfully loaded checkpoint for {model_id} from {checkpoint_path}")
        except Exception as e:
            logger.error(f"Failed to load checkpoint for {model_id}: {e}")

    def save_checkpoint(
        self,
        model_id: str,
        checkpoint_path: str,
        metrics: Optional[Dict[str, Any]] = None,
        epoch: int = 0,
        optimizer_state: Optional[Dict] = None,
    ):
        """Saves a model checkpoint with training metadata."""
        if model_id not in self.models:
            raise ValueError(f"Unknown model_id '{model_id}'")
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        payload = {
            "model_id": model_id,
            "epoch": epoch,
            "metrics": metrics or {},
            "model_state_dict": self.models[model_id].state_dict(),
        }
        if optimizer_state:
            payload["optimizer_state_dict"] = optimizer_state
        torch.save(payload, checkpoint_path)
        logger.info(f"Checkpoint saved: {checkpoint_path}")

    def set_active_model(self, model_id: str):
        if model_id not in self.models:
            raise ValueError(f"Model ID '{model_id}' not found. Available: {list(self.models.keys())}")
        self.active_model_id = model_id
        logger.info(f"Active detection model set to: {model_id}")

    def predict(
        self,
        prepared_inputs: Dict[str, np.ndarray],
        model_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Runs inference using the requested or active model and returns probabilities and risk analysis."""
        m_id = model_id or self.active_model_id
        model = self.models.get(m_id)
        if not model:
            raise ValueError(f"Model '{m_id}' is not loaded.")

        model.eval()
        meta = self.metadata[m_id]
        input_type = meta["input_type"]

        # Route appropriate input tensor
        if input_type == "mfcc_3ch":
            raw_input = prepared_inputs["mfcc_3ch"]
            tensor_in = torch.from_numpy(raw_input).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = model(tensor_in)
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                attn_weights = None
        elif input_type == "mel_spectrogram":
            raw_input = prepared_inputs["mel_spectrogram"]
            tensor_in = torch.from_numpy(raw_input).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits, attn = model(tensor_in)
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                attn_weights = attn.cpu().numpy()[0].tolist() if attn is not None else None
        elif input_type == "raw_waveform":
            raw_input = prepared_inputs["raw_waveform"]
            tensor_in = torch.from_numpy(raw_input).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = model(tensor_in)
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                attn_weights = None
        else:
            raise ValueError(f"Unsupported input type '{input_type}'")

        # Class 0: Genuine, Class 1: Synthetic/Spoof
        prob_genuine = float(probs[0])
        prob_synthetic = float(probs[1])
        prediction_label = "SYNTHETIC" if prob_synthetic >= 0.5 else "GENUINE"
        confidence = float(max(prob_genuine, prob_synthetic))

        return {
            "model_id": m_id,
            "model_name": meta["name"],
            "prediction_label": prediction_label,
            "is_synthetic": prob_synthetic >= 0.5,
            "prob_genuine": round(prob_genuine, 4),
            "prob_synthetic": round(prob_synthetic, 4),
            "confidence": round(confidence, 4),
            "attention_weights": attn_weights,
            "device": str(self.device),
        }


model_registry = ModelRegistry()
