# VoiceShield-AI System Architecture

## 1. High-Level System Architecture

```mermaid
flowchart TD
    subgraph ClientLayer ["Client Presentation Layer (React + TypeScript)"]
        UI_Dash["Overview Dashboard"]
        UI_Live["Live Voice Detection (Web Audio API)"]
        UI_Upload["Upload Audio Analysis"]
        UI_Forensics["Audio Forensics Inspector"]
        UI_Train["Model Training & Tuning"]
        UI_Eval["16-Metric Academic Evaluation"]
        UI_Intel["Attack Intelligence & Logs"]
    end

    subgraph APILayer ["FastAPI Gateway & Ingestion"]
        REST_Audio["/api/audio/upload & /analyze"]
        REST_Models["/api/models & /train"]
        REST_Security["/api/dashboard/stats & /attacks"]
        WS_Stream["/ws/audio-stream (500ms Sliding Window)"]
    end

    subgraph ProcessingPipeline ["Acoustic Preprocessing & Forensics Engine"]
        PP_Resample["16 kHz Resampling & Mono Normalization"]
        PP_Silence["Adaptive Silence Gate & Window Segmentation"]
        FE_LFCC["Linear Frequency Cepstral Coeffs (LFCC)"]
        FE_Mel["Log-Mel Filterbanks & Deltas"]
        FE_Forensics["Spectral Centroid, Bandwidth, ZCR, Chroma"]
    end

    subgraph DeepLearningCore ["Deep Learning Inference & Registry"]
        Mod_A["Model A: Baseline CNN + MFCC"]
        Mod_B["Model B: CNN + BiLSTM + Attention (Primary)"]
        Mod_C["Model C: Pretrained Wav2Vec2 / Transformer"]
        Mod_Spk["Stage 2: Speaker Biometric Verifier (X-Vector)"]
        Mod_Reg["Model Registry & GPU/CPU Manager"]
    end

    subgraph SecurityCore ["Cybersecurity Risk & Prevention Engine"]
        Risk_Agg["Temporal Aggregator (5-Chunk EMA)"]
        Risk_Engine["Risk Engine (LOW, MED, HIGH, CRITICAL)"]
        Inc_Mgr["Incident Manager & SIEM Audit Logger"]
    end

    subgraph StorageLayer ["Persistence Layer"]
        DB_Mongo["MongoDB / Local JSON Fallback Store"]
        Checkpoints["Checkpoints Directory (.pt Weights)"]
        Reports["Reports Directory (JSON, CSV, Figures)"]
    end

    UI_Live <-->|Binary Audio Chunks & JSON Alerts| WS_Stream
    UI_Upload -->|Multipart Audio Upload| REST_Audio
    UI_Dash & UI_Train & UI_Eval --> REST_Models & REST_Security

    WS_Stream & REST_Audio --> ProcessingPipeline
    ProcessingPipeline --> DeepLearningCore
    DeepLearningCore --> SecurityCore
    SecurityCore --> StorageLayer
    SecurityCore -->|Real-Time Decision Payload| WS_Stream & REST_Audio
```

---

## 2. Real-Time Streaming Detection Sequence

```mermaid
sequenceDiagram
    autonumber
    actor User as User / Microphone
    participant Client as React Web Audio API
    participant WS as FastAPI WebSocket (/ws/audio-stream)
    participant Pre as Preprocessor & Feature Extractor
    participant DL as Model B (CNN + BiLSTM + Attention)
    participant Agg as Temporal EMA Aggregator
    participant Risk as Risk Policy Engine
    participant DB as MongoDB / Incident Log

    User->>Client: Speaks into Microphone
    Client->>Client: Captures 500ms PCM Chunk (16 kHz, Float32)
    Client->>WS: Transmits Binary Audio Buffer
    WS->>Pre: Decodes & Padds to 48,000 samples
    Pre->>Pre: Extracts Mel Spectrogram & LFCC
    Pre->>DL: Passes (1, 80, 94) Tensor
    DL->>DL: CNN Feature Map -> BiLSTM -> Temporal Attention
    DL-->>WS: Returns Softmax Probabilities [P_g, P_s]
    WS->>Agg: Ingests Chunk Probability
    Agg->>Agg: Computes 5-window EMA & Stability Score
    Agg->>Risk: Evaluates Aggregated P(Synthetic)
    alt P_s >= 0.85 (CRITICAL THREAT)
        Risk->>DB: Logs Security Incident (INC-XXXX)
        Risk-->>WS: REJECT_AND_LOG_ATTACK
        WS-->>Client: Emits Red Alert Notification & Freeze Signal
    else 0.35 <= P_s < 0.60 (MEDIUM RISK)
        Risk-->>WS: REQUEST_MFA_VERIFICATION
        WS-->>Client: Triggers Secondary Verification
    else P_s < 0.35 (LOW RISK)
        Risk-->>WS: CONTINUE_MONITORING
        WS-->>Client: Displays Genuine Human Live Gauge
    end
```

---

## 3. Database Schema Layout

The persistent layer implements 9 specialized collections:
1. `users`: Credentials, PBKDF2 hashes, RBAC roles (ADMIN, ANALYST, VIEWER).
2. `audio_analysis`: Extracted forensic features, spectral contours, duration.
3. `predictions`: Historical inference decisions, probabilities, latencies.
4. `model_registry`: Model metadata, architecture specs, active model flag.
5. `training_runs`: Training jobs, hyperparameter configs, loss history.
6. `evaluation_reports`: 16 academic metrics, confusion matrices, EER values.
7. `security_alerts`: Unacknowledged high/critical threat notifications.
8. `attack_history`: Detailed forensic incident dossiers, IP addresses, targets.
9. `audit_logs`: SIEM-compliant structured JSON security events.
