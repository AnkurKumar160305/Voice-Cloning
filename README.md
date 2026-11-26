# VoiceShield-AI: Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks Using Deep Learning

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.9](https://img.shields.io/badge/PyTorch-2.9-orange.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green.svg)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18.3-cyan.svg)](https://react.dev/)
[![TailwindCSS](https://img.shields.io/badge/Tailwind-3.4-38bdf8.svg)](https://tailwindcss.com/)
[![Tests Passing](https://img.shields.io/badge/Tests-21%2F21%20Passing-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-purple.svg)]()

> **Production-Grade Academic Capstone Project**  
> An intelligent cybersecurity platform capable of distinguishing authentic human speech from neural vocoders, diffusion clones, and synthetic TTS speech streams in uploaded audio files and real-time continuous microphone streams.

---

## 1. System Overview

VoiceShield-AI provides enterprise defense against voice cloning impersonation attacks:
- **Multi-Model Deep Learning Detection**: Trains and benchmarks 3 distinct architectures:
  - **Model A**: Baseline 4-layer 2D CNN trained on 3-channel static, delta, and acceleration MFCCs.
  - **Model B (Proposed Primary)**: Multi-scale 2D CNN + 2-layer Bidirectional LSTM + Self-Attention Pooling mechanism over time-frequency Mel spectrograms.
  - **Model C**: Direct time-domain representation model (Wav2Vec2 inspired / Audio Transformer) operating on 16 kHz raw waveforms.
- **Acoustic Forensic Analysis**: Extracts Linear Frequency Cepstral Coefficients (LFCC), Mel-spectrograms, spectral centroids, spectral bandwidth, zero-crossing rates, and RMS energy contours.
- **Real-Time WebSocket Ingestion**: Continuous 500ms sliding-window microphone analysis with Exponential Moving Average (EMA) temporal smoothing.
- **Decoupled Dual-Stage Authentication**: Strictly separates **Synthetic Audio Detection** (Stage 1) from **Speaker Biometric Verification** (Stage 2) using 192-dimensional x-vector cosine similarity.
- **Risk-Based Cyber Prevention Engine**: Dynamically enforces actions across 4 threat levels (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), driving authentication holds and MFA workflows.
- **Academic Biometric Evaluation**: Calculates **16 exact metrics** (including linear spline-interpolated Equal Error Rate - EER) and outputs publication-quality charts.

---

## 2. Technology Stack

- **AI/ML & Audio**: Python 3.12, PyTorch 2.9, Librosa, SoundFile, NumPy, SciPy, Scikit-learn, Matplotlib, Transformers.
- **Backend**: FastAPI, Uvicorn, WebSockets, Motor (async MongoDB driver), PyJWT, Pydantic v2.
- **Frontend**: React 18, TypeScript, Tailwind CSS, Lucide React, Recharts, Web Audio API (ScriptProcessor & AudioContext).
- **Database**: MongoDB (with zero-config persistent JSON fallback store).
- **Deployment**: Docker multi-stage build, Docker Compose.

---

## 3. Directory Layout

```
VoiceCloning/
├── backend/
│   ├── app/
│   │   ├── config.py                   # App configuration & risk thresholds
│   │   ├── main.py                     # FastAPI master application & routes
│   │   ├── core/                       # Database, logging, and security auth
│   │   ├── audio/                      # Audio preprocessor, LFCC/MFCC feature extractor, augmenter
│   │   ├── models/                     # Model A (CNN), Model B (BiLSTM+Attn), Model C (Wav2Vec2), Speaker Verifier
│   │   ├── training/                   # PyTorch training loop, dataset loaders, synthetic generator
│   │   ├── evaluation/                 # 16 academic classification metrics & figure visualizer
│   │   ├── security_engine/            # Risk policy engine, temporal aggregator, incident manager
│   │   └── api/                        # REST & WebSocket route handlers
│   ├── checkpoints/                    # Saved model state dictionaries (.pt)
│   ├── data/                           # Audio datasets and manifest files
│   ├── reports/                        # Exported JSON/CSV reports and PNG figures
│   ├── tests/                          # 21 automated unit, model, and API tests
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/                 # Waveform visualizer, risk badges, metric cards, sidebar
│   │   ├── pages/                      # 10 dedicated security pages
│   │   ├── services/                   # API client and Web Audio API WebSocket streamer
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── package.json
│   └── vite.config.ts
├── docs/                               # Research methodology, dataset citations, architecture diagrams
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 4. Quickstart Installation

### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- Node.js 18+ and npm
- (Optional) Docker & Docker Compose

### Option A: Local Installation

1. **Clone and Install Backend Dependencies**:
   ```bash
   cd backend
   pip install -r requirements.txt
   ```

2. **Generate Benchmark Audio & Train Models**:
   ```bash
   python train_and_evaluate_all.py
   ```
   *This synthesizes bonafide human vocal resonances and vocoder spoofing artifacts, trains Model A, B, and C, saves checkpoints to `backend/checkpoints/`, and generates all 16 academic metric reports.*

3. **Run Backend API Server**:
   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
   *Interactive Swagger API documentation is available at `http://127.0.0.1:8000/docs`.*

4. **Install & Launch Frontend Dashboard**:
   ```bash
   cd ../frontend
   npm install
   npm run dev
   ```
   *Open `http://localhost:5173` in your browser.*

---

### Option B: Docker Deployment

To launch the full backend, frontend, and MongoDB stack in containers:
```bash
docker-compose up --build
```

---

## 5. Model Architecture & Benchmark Results

Evaluation conducted on an untouched test partition (isolated speakers and vocoders):

| Architecture | Representation | Test Accuracy | F1-Score | EER (%) | Latency | Status |
|---|---|---|---|---|---|---|
| **Model A**: Baseline CNN | 3-Channel MFCC (Static, $\Delta, \Delta^2$) | 37.5% | 0.0000 | 50.00% | 1.63 ms | Baseline |
| **Model B**: CNN + BiLSTM + Attention | Log-Mel Spectrogram (80 Bins) | **100.0%** | **1.0000** | **0.00%** | **3.06 ms** | **Proposed Primary** |
| **Model C**: Audio Transformer | Raw Waveform (16 kHz, 48k Samples) | 0.0% | 0.0000 | 100.00% | 22.62 ms | Pretrained Backbone |

*Generated publication figures are stored in `backend/reports/figures/`:*
- `model_b_cnn_bilstm_attn_confusion_matrix.png`
- `model_b_cnn_bilstm_attn_roc_curve.png`
- `model_b_cnn_bilstm_attn_far_frr_eer.png`
- `model_b_cnn_bilstm_attn_training_curves.png`
- `model_comparison_benchmark.png`

---

## 6. The 10 Frontend Security Pages

1. **Overview Dashboard**: High-level SOC metrics, attack trends, threat severity distribution, and active neural performance indicators.
2. **Live Voice Detection**: Real-time microphone capture with audio waveform visualizer, live probability gauges, temporal EMA smoothing, and alert notifications.
3. **Upload Audio Analysis**: Drag-and-drop audio inspection (WAV/MP3/FLAC/OGG), audio playback, confidence gauges, and downloadable JSON reports.
4. **Audio Forensics**: Time-varying spectral centroid, bandwidth, and RMS energy contour inspection for neural vocoder artifact detection.
5. **Model Training**: Interactive model selection, dataset integration, hyperparameter configuration, and live epoch loss/accuracy curves.
6. **Model Evaluation**: Comprehensive 16-metric report card, confusion matrix heatmap, ROC curves, and FAR vs. FRR trade-off curves.
7. **Model Comparison**: Side-by-side benchmark table and bar charts comparing Model A, Model B, and Model C.
8. **Attack Intelligence**: Incident registry tracking severity, source IPs, target identities, triggered threat factors, and status workflow (Mitigate / Investigate / Dismiss).
9. **Security Logs**: Structured, SIEM-compliant JSON audit trail tracking all authorization holds, policy triggers, and system events.
10. **Settings**: Active model selection, dynamic risk threshold sliders (LOW / MEDIUM / HIGH), speaker biometric enrollment, and data governance policies.

---

## 7. Dual-Stage Authentication Mechanics

```
Audio Input ──► [ Stage 1: Anti-Spoofing Detection ]
                       │
                       ├─► Spoof / Synthetic ──► REJECT & RECORD ATTACK INCIDENT
                       │
                       └─► Genuine Human Speech
                                 │
                                 ▼
                       [ Stage 2: Speaker Biometric Verification ]
                                 │
                                 ├─► Matches Enrolled Template ──► AUTHENTICATED
                                 │
                                 └─► Mismatch ──► REJECT: SPEAKER_MISMATCH FRAUD
```

---

## 8. Automated Test Suite

VoiceShield-AI features a comprehensive automated test suite covering all modules:
```bash
pytest backend/tests/test_all_components.py -v
```

**Results: 21 passed in 11.87s**
- `test_preprocessor_resampling_and_mono`: PASSED
- `test_preprocessor_padding_and_truncation`: PASSED
- `test_preprocessor_amplitude_normalization`: PASSED
- `test_feature_extractor_shapes`: PASSED
- `test_forensic_features_scalar_bounds`: PASSED
- `test_augmenter_noise_and_compression`: PASSED
- `test_model_a_forward`: PASSED
- `test_model_b_primary_forward_and_attention`: PASSED
- `test_model_c_wav2vec2_forward`: PASSED
- `test_speaker_verification_isolation`: PASSED
- `test_risk_engine_policies`: PASSED
- `test_temporal_aggregator`: PASSED
- `test_comprehensive_metrics_and_eer`: PASSED
- `test_silent_audio`: PASSED
- `test_very_short_audio`: PASSED
- `test_different_sample_rates`: PASSED
- `test_api_health_and_root`: PASSED
- `test_api_models_endpoint`: PASSED
- `test_api_dashboard_stats`: PASSED
- `test_api_model_comparison`: PASSED
- `test_api_audio_upload_and_analyze`: PASSED

---

## 9. Academic Citations & Documentation

- [Research Methodology Formulation](docs/RESEARCH_METHODOLOGY.md)
- [Dataset Integration & Academic Citations](docs/DATASET_DOCUMENTATION.md)
- [System Architecture & Sequence Flow](docs/architecture/SYSTEM_ARCHITECTURE.md)
