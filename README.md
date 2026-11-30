# VOICEGUARD AI

**AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks Using Deep Learning, LangGraph and RAG**

## Overview
VOICEGUARD AI is a single-page Streamlit application that detects whether an uploaded or microphone-recorded voice sample is **Genuine Human Speech** or **AI-Generated / Cloned Speech** using a Mel-Spectrogram Convolutional Neural Network (CNN) trained on the **ASVspoof 2019 Logical Access (LA)** dataset. Predictions are explained using a 4-node **LangGraph** workflow backed by a **FAISS** vector store and **Google Gemini API** (with deterministic fallback), paired with risk-based security recommendations.

> **Important Distinction:** Synthetic speech detection determines whether audio is human or AI-generated. It does **not** perform biometric speaker identity verification.

## Architecture
- **Audio Preprocessing (`src/preprocessing.py`):** Loads `.wav` / `.flac`, converts to 16 kHz mono, trims silence, normalizes amplitude, zero-pads short audio, segments long audio into overlapping 2-second windows, and extracts 128-bin log-Mel spectrograms.
- **Deep Learning Model (`src/model.py`):** 4-block 2D CNN (`Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d -> Dropout2d`) with adaptive average pooling and fully connected binary classifier (`0 = Bonafide`, `1 = Spoof`).
- **Dataset & Evaluation (`src/dataset.py`, `train.py`, `evaluate.py`):** Uses official ASVspoof 2019 LA train/dev/eval partitions with zero speaker leakage, class-weighted loss, dev-set threshold calibration, and recording-level evaluation on the untouched eval set.
- **LangGraph + RAG + Security (`src/rag_agent.py`, `src/security_policy.py`, `build_rag.py`):** 4-node graph (`prediction_node -> retrieval_node -> explanation_node -> security_action_node`) grounded in `knowledge_base/`.
- **Single-Page Dashboard (`app.py`):** Dark-themed Streamlit UI with Header, Voice Input, Detection Results, Model Performance, and AI Explanation & Security.

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and set your Gemini API key (optional — deterministic fallback works without it):
```bash
cp .env.example .env
```

### 3. Dataset (Zero Large Downloads Required)
By default, `python train.py` automatically generates and uses a lightweight local acoustic dataset in `data/sample_audio/` (~10 MB, 160 WAV clips across train/dev/eval) so you can train and evaluate in seconds.
*(Optional)* If you have the official **ASVspoof 2019 Logical Access (LA)** dataset, place it in `data/ASVspoof2019_LA/` and `train.py` / `evaluate.py` will automatically use it.
```text
data/ASVspoof2019_LA/
├── ASVspoof2019_LA_cm_protocols/
├── ASVspoof2019_LA_train/flac/
├── ASVspoof2019_LA_dev/flac/
└── ASVspoof2019_LA_eval/flac/
```

### 4. Build the RAG Vector Store
```bash
python build_rag.py
```

### 5. Train and Evaluate the CNN Model
```bash
python train.py
python evaluate.py
```

### 6. Launch the Dashboard
```bash
streamlit run app.py
```

## Running Tests
```bash
pytest -v
```
