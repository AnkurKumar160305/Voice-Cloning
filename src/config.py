"""Centralized configuration for VOICEGUARD AI.
Loads environment variables and defines deterministic audio, model, and RAG parameters.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Directories
DATA_DIR = Path(os.getenv("ASVSPOOF_LA_DIR", str(BASE_DIR / "data" / "ASVspoof2019_LA")))
MODELS_DIR = BASE_DIR / "models"
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
FAISS_INDEX_DIR = BASE_DIR / "faiss_index"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

for _d in (MODELS_DIR, KNOWLEDGE_BASE_DIR, FAISS_INDEX_DIR, ARTIFACTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Saved model & artifact paths
CHECKPOINT_PATH = MODELS_DIR / "best_model.pth"
EVALUATION_METRICS_PATH = ARTIFACTS_DIR / "evaluation_metrics.json"
CLASSIFICATION_REPORT_PATH = ARTIFACTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = ARTIFACTS_DIR / "confusion_matrix.png"
TRAINING_HISTORY_PATH = ARTIFACTS_DIR / "training_history.json"
TRAINING_ACCURACY_PATH = ARTIFACTS_DIR / "training_accuracy.png"
TRAINING_LOSS_PATH = ARTIFACTS_DIR / "training_loss.png"
DATASET_DIST_PATH = ARTIFACTS_DIR / "dataset_distribution.png"

# Audio & Mel Spectrogram configuration (identical for training, evaluation & inference)
SAMPLE_RATE = 16000
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 256
WINDOW_SECONDS = float(os.getenv("VOICEGUARD_WINDOW_SECONDS", "2.0"))
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)
WINDOW_HOP_SECONDS = float(os.getenv("VOICEGUARD_WINDOW_HOP_SECONDS", "1.0"))
WINDOW_HOP_SAMPLES = int(SAMPLE_RATE * WINDOW_HOP_SECONDS)

# Initially supported audio formats (strict validation; no silent unsupported pass-through)
SUPPORTED_EXTENSIONS = (".wav", ".flac", ".mp3")

# Minimum energy/duration thresholds for safe audio validation
MIN_AUDIO_SECONDS = 0.25
SILENCE_RMS_THRESHOLD = 1e-4

# Decision & security uncertainty configuration
DEFAULT_THRESHOLD = 0.50
UNCERTAIN_MARGIN = 0.12  # [threshold - margin, threshold + margin] -> UNCERTAIN

# Reproducibility
RANDOM_SEED = 42

# RAG & Gemini API configuration
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
RAG_TOP_K = 4
