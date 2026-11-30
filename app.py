"""VOICEGUARD AI — Single-Page Streamlit Dashboard.
Run with: streamlit run app.py
"""

from __future__ import annotations

import json
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.config import (
    CHECKPOINT_PATH,
    CONFUSION_MATRIX_PATH,
    EVALUATION_METRICS_PATH,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    HOP_LENGTH,
    SAMPLE_RATE,
    TRAINING_ACCURACY_PATH,
    TRAINING_LOSS_PATH,
)
from src.inference import PredictionResult, VoiceGuardPredictor
from src.preprocessing import AudioValidationError, load_and_clean_audio
from src.rag_agent import is_faiss_available, run_rag_pipeline

st.set_page_config(
    page_title="VOICEGUARD AI — Voice Cloning Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Dark-themed custom CSS (single-page layout, no sidebar)
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #1e1b4b 0%, #0b1120 45%, #060b18 100%);
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] { display: none; }
    .vg-hero {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.92), rgba(49, 46, 129, 0.45));
        border: 1px solid rgba(99, 102, 241, 0.45);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 0.65rem 1.2rem;
        box-shadow: 0 4px 16px rgba(99, 102, 241, 0.35);
    }
    .vg-badge {
        display: inline-block;
        padding: 0.32rem 0.8rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 0.5rem;
        margin-bottom: 0.35rem;
    }
    .vg-badge-ok { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid #10b981; }
    .vg-badge-warn { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid #f59e0b; }
    .vg-badge-err { background: rgba(239, 68, 68, 0.16); color: #f87171; border: 1px solid #ef4444; }
    .vg-verdict-genuine {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(6, 78, 59, 0.25));
        border: 2px solid #10b981;
        border-radius: 14px;
        padding: 1.25rem;
        margin-bottom: 1rem;
    }
    .vg-verdict-synthetic {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.18), rgba(127, 29, 29, 0.25));
        border: 2px solid #ef4444;
        border-radius: 14px;
        padding: 1.25rem;
        margin-bottom: 1rem;
    }
    .vg-verdict-uncertain {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.18), rgba(120, 53, 15, 0.25));
        border: 2px solid #f59e0b;
        border-radius: 14px;
        padding: 1.25rem;
        margin-bottom: 1rem;
    }
    .vg-section-title {
        color: #93c5fd;
        font-size: 1.25rem;
        font-weight: 700;
        border-bottom: 1px solid rgba(99, 102, 241, 0.3);
        padding-bottom: 0.45rem;
        margin-top: 1.4rem;
        margin-bottom: 0.95rem;
    }
    .vg-mini-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 12px;
        padding: 0.75rem 0.95rem;
        height: 100%;
    }
    .vg-mini-title {
        color: #a5b4fc;
        font-size: 0.85rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .vg-mini-desc {
        color: #94a3b8;
        font-size: 0.78rem;
        line-height: 1.35;
    }
    .vg-footer {
        margin-top: 2.2rem;
        padding-top: 0.9rem;
        border-top: 1px solid rgba(51, 65, 85, 0.6);
        text-align: center;
        color: #64748b;
        font-size: 0.82rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_predictor() -> Optional[VoiceGuardPredictor]:
    if not CHECKPOINT_PATH.exists():
        return None
    return VoiceGuardPredictor(CHECKPOINT_PATH)


def plot_waveform(y: np.ndarray, sr: int = SAMPLE_RATE):
    fig, ax = plt.subplots(figsize=(8, 2.4), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    t = np.linspace(0, len(y) / float(sr), num=len(y))
    ax.plot(t, y, color="#38bdf8", linewidth=0.7)
    ax.set_xlabel("Time (s)", color="#cbd5e1")
    ax.set_ylabel("Amplitude", color="#cbd5e1")
    ax.set_title("Normalized Audio Waveform (16 kHz Mono)", color="#f8fafc", fontsize=10)
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    return fig


def plot_mel_spectrogram(mel: np.ndarray, sr: int = SAMPLE_RATE):
    fig, ax = plt.subplots(figsize=(8, 3.0), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    duration = (mel.shape[1] * HOP_LENGTH) / float(sr)
    im = ax.imshow(
        mel,
        aspect="auto",
        origin="lower",
        cmap="magma",
        extent=[0, duration, 0, mel.shape[0]],
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Normalized dB", color="#cbd5e1")
    cbar.ax.yaxis.set_tick_params(color="#94a3b8")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#94a3b8")
    ax.set_xlabel("Time (s)", color="#cbd5e1")
    ax.set_ylabel("Mel Frequency Bins", color="#cbd5e1")
    ax.set_title("Log-Mel Spectrogram", color="#f8fafc", fontsize=10)
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    return fig


def _resolve_audio_input(uploaded_file, recorded_audio) -> Tuple[Optional[bytes], Optional[str], str]:
    if recorded_audio is not None:
        return recorded_audio.getvalue(), getattr(recorded_audio, "name", "mic_recording.wav"), "Microphone Recording"
    if uploaded_file is not None:
        return uploaded_file.getvalue(), uploaded_file.name, f"Uploaded File ({uploaded_file.name})"
    return None, None, ""


# ==============================================================================
# SECTION 1: HEADER
# ==============================================================================
st.markdown(
    """
    <div class="vg-hero">
        <h1 style="margin:0; color:#f8fafc; font-size:2.1rem; letter-spacing:0.5px;">🛡️ VOICEGUARD AI</h1>
        <p style="margin:0.4rem 0 0 0; color:#cbd5e1; font-size:1.02rem;">
            AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks
            Using Deep Learning (Mel-Spectrogram CNN), LangGraph ReAct Agent &amp; FAISS RAG
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

model_ready = CHECKPOINT_PATH.exists()
rag_ready = is_faiss_available()
gemini_ready = bool(GEMINI_API_KEY)

st.markdown(
    f"""
    <div style="margin-bottom: 0.9rem;">
        <span class="vg-badge {'vg-badge-ok' if model_ready else 'vg-badge-err'}">
            CNN Model: {'Trained & Ready' if model_ready else 'Not Trained (Run train.py)'}
        </span>
        <span class="vg-badge {'vg-badge-ok' if rag_ready else 'vg-badge-warn'}">
            RAG Knowledge Base: {'FAISS Index Ready' if rag_ready else 'Fallback Mode (Run build_rag.py)'}
        </span>
        <span class="vg-badge {'vg-badge-ok' if gemini_ready else 'vg-badge-warn'}">
            LLM Explanation: {f'Gemini ({GEMINI_MODEL})' if gemini_ready else 'Deterministic Fallback (No API Key)'}
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

a1, a2, a3, a4 = st.columns(4)
with a1:
    st.markdown(
        '<div class="vg-mini-card"><div class="vg-mini-title">1. Audio Pipeline</div>'
        '<div class="vg-mini-desc">16 kHz mono, silence trim, zero-pad &amp; 128-bin Mel spectrogram</div></div>',
        unsafe_allow_html=True,
    )
with a2:
    st.markdown(
        '<div class="vg-mini-card"><div class="vg-mini-title">2. Deep Learning CNN</div>'
        '<div class="vg-mini-desc">4-block 2D CNN binary classifier with window probability averaging</div></div>',
        unsafe_allow_html=True,
    )
with a3:
    st.markdown(
        '<div class="vg-mini-card"><div class="vg-mini-title">3. LangGraph ReAct Agent</div>'
        '<div class="vg-mini-desc">Autonomous tool-calling agent grounding explanations in policy</div></div>',
        unsafe_allow_html=True,
    )
with a4:
    st.markdown(
        '<div class="vg-mini-card"><div class="vg-mini-title">4. FAISS + Embeddings</div>'
        '<div class="vg-mini-desc">all-MiniLM-L6-v2 semantic retrieval over security docs</div></div>',
        unsafe_allow_html=True,
    )

# ==============================================================================
# SECTION 2: VOICE INPUT
# ==============================================================================
st.markdown('<div class="vg-section-title">1. Voice Input</div>', unsafe_allow_html=True)

col_up, col_mic = st.columns(2)
with col_up:
    uploaded_file = st.file_uploader(
        "Upload a voice recording (WAV, FLAC, or MP3)",
        type=["wav", "flac", "mp3"],
        help="Supported formats: .wav, .flac, and .mp3",
    )
with col_mic:
    recorded_audio = st.audio_input("Or record your voice using a microphone")

audio_bytes, audio_name, audio_source_label = _resolve_audio_input(uploaded_file, recorded_audio)

if audio_bytes is not None:
    st.caption(f"Active Audio Source: **{audio_source_label}**")
    st.audio(audio_bytes)
    try:
        cleaned_wave, cleaned_sr = load_and_clean_audio(audio_bytes, filename=audio_name)
        st.pyplot(plot_waveform(cleaned_wave, cleaned_sr), clear_figure=True)
    except AudioValidationError as exc:
        st.error(f"Audio validation error: {exc}")

analyze_clicked = st.button("Analyze Voice", type="primary", use_container_width=True)

if analyze_clicked:
    if audio_bytes is None:
        st.warning("Please upload a WAV/FLAC file or record audio via the microphone first.")
    elif not model_ready:
        st.error(
            "Trained model checkpoint (`models/best_model.pth`) not found. "
            "Please place the ASVspoof 2019 LA dataset in `data/ASVspoof2019_LA/` and run `python train.py`."
        )
    else:
        with st.spinner("Running Mel-Spectrogram CNN inference and LangGraph RAG analysis..."):
            try:
                predictor = get_predictor()
                pred: PredictionResult = predictor.predict(audio_bytes, filename=audio_name)
                rag_state = run_rag_pipeline(
                    verdict=pred.verdict,
                    confidence=pred.confidence,
                    genuine_prob=pred.genuine_prob,
                    synthetic_prob=pred.synthetic_prob,
                    duration_sec=pred.duration_sec,
                    num_windows=pred.num_windows,
                )
                st.session_state["last_prediction"] = pred
                st.session_state["last_rag"] = rag_state
            except AudioValidationError as exc:
                st.error(f"Audio validation failed: {exc}")
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")

# ==============================================================================
# SECTION 3: DETECTION RESULTS
# ==============================================================================
st.markdown('<div class="vg-section-title">2. Detection Results</div>', unsafe_allow_html=True)

pred_res: Optional[PredictionResult] = st.session_state.get("last_prediction")
rag_res: Optional[dict] = st.session_state.get("last_rag")

if pred_res is None:
    st.info("Upload or record an audio sample above and click **Analyze Voice** to view detection results.")
else:
    if pred_res.verdict == "Genuine":
        css_cls = "vg-verdict-genuine"
        title_txt = "✅ Genuine Human Voice"
        title_color = "#34d399"
    elif pred_res.verdict == "Synthetic":
        css_cls = "vg-verdict-synthetic"
        title_txt = "🚨 AI-Generated / Cloned Voice"
        title_color = "#f87171"
    else:
        css_cls = "vg-verdict-uncertain"
        title_txt = "⚠️ Uncertain / Borderline Audio"
        title_color = "#fbbf24"

    risk_label = (rag_res or {}).get("risk_level", "N/A")
    st.markdown(
        f"""
        <div class="{css_cls}">
            <h2 style="margin:0; color:{title_color};">{title_txt}</h2>
            <p style="margin:0.4rem 0 0 0; color:#e2e8f0;">
                <strong>Confidence:</strong> {pred_res.confidence:.1f}% &nbsp;|&nbsp;
                <strong>Risk Classification:</strong> {risk_label} &nbsp;|&nbsp;
                <strong>Analyzed:</strong> {pred_res.duration_sec:.2f}s ({pred_res.num_windows} window(s), threshold={pred_res.threshold:.2f})
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Prediction Confidence", f"{pred_res.confidence:.1f}%")
    m2.metric("Genuine Probability", f"{pred_res.genuine_prob * 100:.1f}%")
    m3.metric("Synthetic Probability", f"{pred_res.synthetic_prob * 100:.1f}%")

    p1, p2 = st.columns(2)
    with p1:
        st.caption(f"Genuine Human Speech Score ({pred_res.genuine_prob * 100:.1f}%)")
        st.progress(min(max(pred_res.genuine_prob, 0.0), 1.0))
    with p2:
        st.caption(f"AI-Generated / Cloned Score ({pred_res.synthetic_prob * 100:.1f}%)")
        st.progress(min(max(pred_res.synthetic_prob, 0.0), 1.0))

    st.pyplot(plot_mel_spectrogram(pred_res.mel_spectrogram, pred_res.sample_rate), clear_figure=True)

# ==============================================================================
# SECTION 4: MODEL PERFORMANCE
# ==============================================================================
st.markdown('<div class="vg-section-title">3. Model Performance (Held-Out Test Set)</div>', unsafe_allow_html=True)

if EVALUATION_METRICS_PATH.exists():
    metrics = json.loads(EVALUATION_METRICS_PATH.read_text(encoding="utf-8"))
    st.caption(
        f"📌 **Dataset:** {metrics.get('dataset', 'Held-Out Eval')} | "
        f"{metrics.get('note', 'These metrics represent overall performance on the held-out evaluation set, not the accuracy of an individual recording.')} "
        f"(Evaluated samples: **{metrics.get('num_samples', 'N/A'):,}**, Decision threshold: **{metrics.get('threshold', 0.5):.2f}**)"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    c2.metric("Precision (Spoof)", f"{metrics['precision'] * 100:.2f}%")
    c3.metric("Recall (Spoof)", f"{metrics['recall'] * 100:.2f}%")
    c4.metric("F1-Score (Spoof)", f"{metrics['f1_score'] * 100:.2f}%")

    g1, g2, g3 = st.columns(3)
    with g1:
        if CONFUSION_MATRIX_PATH.exists():
            st.image(str(CONFUSION_MATRIX_PATH), caption="Confusion Matrix", use_container_width=True)
    with g2:
        if TRAINING_ACCURACY_PATH.exists():
            st.image(str(TRAINING_ACCURACY_PATH), caption="Training vs Validation Accuracy", use_container_width=True)
    with g3:
        if TRAINING_LOSS_PATH.exists():
            st.image(str(TRAINING_LOSS_PATH), caption="Training vs Validation Loss", use_container_width=True)
else:
    st.info(
        "No evaluation metrics found yet (`artifacts/evaluation_metrics.json`). "
        "Train and evaluate the CNN on the official ASVspoof 2019 LA dataset using:\n\n"
        "```bash\npython train.py\npython evaluate.py\n```"
    )

# ==============================================================================
# SECTION 5: AI EXPLANATION AND SECURITY
# ==============================================================================
st.markdown('<div class="vg-section-title">4. AI Explanation &amp; Security Recommendations</div>', unsafe_allow_html=True)

if rag_res is None:
    st.info("Analyze an audio sample to generate the LangGraph RAG explanation and security recommendation.")
else:
    mode_label = (
        "Gemini ReAct Agent + FAISS RAG"
        if rag_res.get("explanation_mode") == "gemini_react"
        else "LangGraph ReAct Fallback + Knowledge Base"
    )
    st.caption(f"Agent: **{rag_res.get('agent_type', 'LangGraph ReAct Agent')}** | Mode: **{mode_label}** | Vector DB: **{rag_res.get('rag_status', 'N/A')}**")

    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader("RAG-Generated Explanation")
        st.write(rag_res.get("explanation", ""))

        st.subheader("Potential Attack Characteristics")
        st.write(rag_res.get("attack_characteristics", ""))

    with right_col:
        st.subheader("Security Recommendation")
        st.markdown(f"**Risk Level:** `{rag_res.get('risk_level', 'N/A')}`")
        st.markdown(f"**Action:** {rag_res.get('security_action', 'N/A')}")
        st.markdown(f"**Recommended Verification:** {rag_res.get('recommended_verification', 'N/A')}")
        st.warning(rag_res.get("identity_disclaimer", ""))

    sources = rag_res.get("retrieved_sources", [])
    snippets = rag_res.get("retrieved_snippets", [])
    with st.expander(f"Retrieved Knowledge Snippets ({len(snippets)}) — Sources: {', '.join(sources) or 'None'}"):
        for i, snip in enumerate(snippets, start=1):
            st.markdown(f"**Snippet {i}:** {snip}")

st.markdown(
    '<div class="vg-footer">🛡️ VOICEGUARD AI — Academic Capstone Project | PyTorch Mel-CNN • LangGraph ReAct Agent • FAISS Vector DB • Streamlit</div>',
    unsafe_allow_html=True,
)
