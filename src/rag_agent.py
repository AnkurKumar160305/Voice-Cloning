"""LangGraph + FAISS + Gemini RAG agent for VOICEGUARD AI.
Explains authoritative CNN predictions and recommends security actions.
Includes graceful fallback when FAISS index or Gemini API is unavailable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, StateGraph

from src.config import (
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_DIR,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    KNOWLEDGE_BASE_DIR,
    RAG_TOP_K,
)
from src.security_policy import evaluate_security_policy


class VoiceGuardState(TypedDict, total=False):
    # Inputs from authoritative CNN
    verdict: str
    confidence: float
    genuine_prob: float
    synthetic_prob: float
    duration_sec: float
    num_windows: int
    # Retrieval outputs
    retrieved_snippets: List[str]
    retrieved_sources: List[str]
    rag_status: str
    # Explanation outputs
    explanation: str
    explanation_mode: str  # "gemini" or "fallback"
    # Security outputs
    risk_level: str
    security_action: str
    recommended_verification: str
    attack_characteristics: str
    identity_disclaimer: str


def is_faiss_available(index_dir: Path = FAISS_INDEX_DIR) -> bool:
    return (Path(index_dir) / "index.faiss").exists() and (Path(index_dir) / "index.pkl").exists()


def _build_retrieval_query(state: VoiceGuardState) -> str:
    verdict = state.get("verdict", "Uncertain")
    if verdict == "Synthetic":
        return "voice cloning synthetic speech neural vocoder spectral artifacts high risk security MFA"
    if verdict == "Uncertain":
        return "uncertain deepfake detection audio noise borderline prediction step-up verification"
    return "genuine bonafide human speech ASVspoof detection monitoring identity verification"


def prediction_node(state: VoiceGuardState) -> Dict[str, Any]:
    """Pass through authoritative CNN prediction without altering verdict or probabilities."""
    return {
        "verdict": state["verdict"],
        "confidence": float(state["confidence"]),
        "genuine_prob": float(state["genuine_prob"]),
        "synthetic_prob": float(state["synthetic_prob"]),
    }


def retrieval_node(state: VoiceGuardState) -> Dict[str, Any]:
    """Retrieve relevant domain knowledge from FAISS (or fallback to local docs)."""
    query = _build_retrieval_query(state)

    if is_faiss_available(FAISS_INDEX_DIR):
        try:
            from langchain_community.vectorstores import FAISS
            from langchain_huggingface import HuggingFaceEmbeddings

            embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
            vector_store = FAISS.load_local(
                str(FAISS_INDEX_DIR),
                embeddings,
                allow_dangerous_deserialization=True,
            )
            docs = vector_store.similarity_search(query, k=RAG_TOP_K)
            snippets = [d.page_content.strip() for d in docs]
            sources = sorted({str(d.metadata.get("source", "knowledge_base")) for d in docs})
            return {
                "retrieved_snippets": snippets,
                "retrieved_sources": sources,
                "rag_status": "FAISS Active",
            }
        except Exception as exc:
            return _fallback_keyword_retrieval(f"FAISS load error ({exc})")

    return _fallback_keyword_retrieval("FAISS index not built")


def _fallback_keyword_retrieval(reason: str) -> Dict[str, Any]:
    """Graceful fallback when FAISS index is missing or unreadable."""
    snippets: List[str] = []
    sources: List[str] = []
    for md_path in sorted(Path(KNOWLEDGE_BASE_DIR).glob("*.md"))[:2]:
        try:
            text = md_path.read_text(encoding="utf-8").strip()
            snippets.append(text[:450] + ("..." if len(text) > 450 else ""))
            sources.append(md_path.name)
        except Exception:
            continue
    return {
        "retrieved_snippets": snippets,
        "retrieved_sources": sources,
        "rag_status": f"Fallback ({reason})",
    }


def explanation_node(state: VoiceGuardState) -> Dict[str, Any]:
    """Generate an explanation using Gemini API, falling back cleanly if unavailable."""
    verdict = state.get("verdict", "Uncertain")
    confidence = state.get("confidence", 0.0)
    genuine_prob = state.get("genuine_prob", 0.0)
    synthetic_prob = state.get("synthetic_prob", 0.0)
    snippets = state.get("retrieved_snippets", [])
    sources = state.get("retrieved_sources", [])

    context_block = "\n\n".join(f"- {s}" for s in snippets) if snippets else "No retrieved context."

    if GEMINI_API_KEY:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=GEMINI_MODEL,
                google_api_key=GEMINI_API_KEY,
                temperature=0.2,
            )
            prompt = (
                "You are VOICEGUARD AI, a voice-cloning security analyst.\n"
                "Explain the CNN model's audio authenticity result clearly and concisely for a user.\n"
                "RULES:\n"
                "1. The CNN verdict is AUTHORITATIVE. Never contradict or override it.\n"
                "2. Clearly distinguish synthetic speech detection from speaker identity verification.\n"
                "3. Ground your explanation in the retrieved knowledge snippets below.\n"
                "4. Keep the response to 2 short paragraphs.\n\n"
                f"CNN Verdict: {verdict}\n"
                f"Confidence: {confidence:.1f}%\n"
                f"Genuine Probability: {genuine_prob * 100:.1f}%\n"
                f"Synthetic Probability: {synthetic_prob * 100:.1f}%\n"
                f"Analyzed Duration: {state.get('duration_sec', 0.0):.2f}s "
                f"({state.get('num_windows', 1)} window(s))\n\n"
                f"Retrieved Knowledge Context (Sources: {', '.join(sources) or 'none'}):\n"
                f"{context_block}\n"
            )
            response = llm.invoke(prompt)
            content = getattr(response, "content", str(response)).strip()
            if content:
                return {"explanation": content, "explanation_mode": "gemini"}
        except Exception:
            pass

    # Deterministic fallback explanation
    if verdict == "Synthetic":
        summary = (
            f"The Mel Spectrogram CNN classified this recording as **AI-Generated / Cloned Voice** "
            f"with **{confidence:.1f}%** confidence (Synthetic: {synthetic_prob * 100:.1f}%, "
            f"Genuine: {genuine_prob * 100:.1f}%). High-probability spoof detections typically reflect "
            f"neural vocoder artifacts, smoothed spectral envelopes, or unnatural high-frequency harmonics."
        )
    elif verdict == "Uncertain":
        summary = (
            f"The Mel Spectrogram CNN returned an **Uncertain** result (Genuine: "
            f"{genuine_prob * 100:.1f}%, Synthetic: {synthetic_prob * 100:.1f}%). Because the score "
            f"falls near the calibrated decision boundary, background noise, short speech duration, "
            f"or recording quality may be obscuring acoustic cues."
        )
    else:
        summary = (
            f"The Mel Spectrogram CNN classified this recording as **Genuine Human Voice** "
            f"with **{confidence:.1f}%** confidence (Genuine: {genuine_prob * 100:.1f}%, "
            f"Synthetic: {synthetic_prob * 100:.1f}%). The log-Mel time-frequency patterns align "
            f"with natural human vocal tract articulation rather than synthetic vocoder output."
        )

    if snippets:
        summary += (
            f"\n\n**Knowledge Base Context ({', '.join(sources)}):** {snippets[0][:320]}"
        )

    return {"explanation": summary, "explanation_mode": "fallback"}


def security_action_node(state: VoiceGuardState) -> Dict[str, Any]:
    """Apply deterministic security policy rules based on the CNN verdict."""
    return evaluate_security_policy(
        verdict=state.get("verdict", "Uncertain"),
        genuine_prob=float(state.get("genuine_prob", 0.0)),
        synthetic_prob=float(state.get("synthetic_prob", 0.0)),
    )


def build_voiceguard_graph():
    """Compile the 4-node LangGraph workflow."""
    graph = StateGraph(VoiceGuardState)
    graph.add_node("prediction_node", prediction_node)
    graph.add_node("retrieval_node", retrieval_node)
    graph.add_node("explanation_node", explanation_node)
    graph.add_node("security_action_node", security_action_node)

    graph.set_entry_point("prediction_node")
    graph.add_edge("prediction_node", "retrieval_node")
    graph.add_edge("retrieval_node", "explanation_node")
    graph.add_edge("explanation_node", "security_action_node")
    graph.add_edge("security_action_node", END)
    return graph.compile()


def run_rag_pipeline(
    verdict: str,
    confidence: float,
    genuine_prob: float,
    synthetic_prob: float,
    duration_sec: float = 0.0,
    num_windows: int = 1,
) -> VoiceGuardState:
    """Execute the full 4-node LangGraph RAG & Security pipeline."""
    app = build_voiceguard_graph()
    initial_state: VoiceGuardState = {
        "verdict": verdict,
        "confidence": confidence,
        "genuine_prob": genuine_prob,
        "synthetic_prob": synthetic_prob,
        "duration_sec": duration_sec,
        "num_windows": num_windows,
    }
    return app.invoke(initial_state)
