# 🛡️ VOICEGUARD AI

**AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks Using Deep Learning, LangGraph ReAct Agent, and RAG**

## Overview
VOICEGUARD AI is a single-page Streamlit web application that detects whether an uploaded or microphone-recorded voice sample is **Genuine Human Speech** or **AI-Generated / Cloned Speech**.

It combines:
- **One Deep Learning Model:** A 4-block 2D **Mel-Spectrogram CNN** (`src/model.py`) trained on real human speech (`LibriSpeech`) vs. AI-synthesized TTS speech (`System.Speech`), with optional support for the official ASVspoof 2019 LA dataset.
- **Classification Metrics:** Real held-out evaluation metrics (**Accuracy, Precision, Recall, F1-Score**), confusion matrix, and training/validation curves (`evaluate.py`, `artifacts/`).
- **LangGraph ReAct Agent + RAG:** A `create_react_agent` workflow (`src/rag_agent.py`) powered by **Google Gemini API** (with deterministic fallback), **HuggingFace `all-MiniLM-L6-v2` embeddings**, and a **FAISS** vector database (`faiss_index/`) grounded in `knowledge_base/`.
- **Security Policy Engine:** Risk-based authentication holds, MFA recommendations, and an explicit speaker-identity disclaimer (`src/security_policy.py`).

> **Important Distinction:** Synthetic speech detection determines **whether** audio is human-generated or AI-synthesized. It does **not** perform biometric speaker identity verification.

## Project Structure
```text
d:\VoiceCloning\
├── app.py                   # Single-page dark-themed Streamlit dashboard
├── train.py                 # CNN training + dev-set threshold calibration
├── evaluate.py              # Held-out evaluation + confusion matrix & metrics JSON
├── build_rag.py             # Builds FAISS vector index from knowledge_base/
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
├── knowledge_base/          # Domain markdown docs for RAG
├── faiss_index/             # Persisted FAISS vector database
├── models/best_model.pth    # Trained MelSpectrogramCNN checkpoint
├── artifacts/               # Evaluation metrics JSON & matplotlib plots
├── src/
│   ├── config.py            # Audio, model, and RAG hyperparameters
│   ├── preprocessing.py     # 16 kHz mono, silence trim, zero-pad, Mel spectrogram
│   ├── dataset.py           # Real LibriSpeech vs TTS loader (+ optional ASVspoof)
│   ├── model.py             # MelSpectrogramCNN architecture
│   ├── inference.py         # Overlapping-window inference & probability averaging
│   ├── rag_agent.py         # LangGraph ReAct Agent + FAISS + Gemini + fallback
│   └── security_policy.py   # Deterministic risk & MFA recommendation rules
└── tests/
    └── test_pipeline.py     # Automated pytest suite
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add your `GEMINI_API_KEY` (optional — deterministic fallback works without it):
```bash
cp .env.example .env
```

### 3. Build the FAISS Vector Store
```bash
python build_rag.py
```

### 4. Train & Evaluate the CNN Model
No large dataset download is required. `train.py` automatically prepares a lightweight (~15 MB) **Real Human Speech (LibriSpeech) vs. AI TTS** dataset in `data/sample_audio/`:
```bash
python train.py --epochs 10
python evaluate.py
```
*(Optional)* If you have the official **ASVspoof 2019 Logical Access (LA)** dataset, place it in `data/ASVspoof2019_LA/` (or set `ASVSPOOF_LA_DIR` in `.env`) and `train.py` / `evaluate.py` will use it automatically.

### 5. Launch the Dashboard
```bash
streamlit run app.py
```

## Running Tests
```bash
pytest -v
```
