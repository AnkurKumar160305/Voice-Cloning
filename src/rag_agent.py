"""LangGraph ReAct Agent + FAISS Vector DB + HuggingFace Embeddings + Gemini API.
Uses `create_react_agent` with tools to query the FAISS knowledge base and
apply deterministic security policies while keeping the CNN verdict authoritative.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from src.config import (
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_DIR,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    KNOWLEDGE_BASE_DIR,
    RAG_TOP_K,
)
from src.security_policy import evaluate_security_policy


def is_faiss_available(index_dir: Path = FAISS_INDEX_DIR) -> bool:
    return (Path(index_dir) / "index.faiss").exists() and (Path(index_dir) / "index.pkl").exists()


def _retrieve_from_faiss(query: str) -> Dict[str, Any]:
    """Query the FAISS vector database using HuggingFace sentence-transformer embeddings."""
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
            return {
                "snippets": [d.page_content.strip() for d in docs],
                "sources": sorted({str(d.metadata.get("source", "knowledge_base")) for d in docs}),
                "rag_status": "FAISS Active",
            }
        except Exception as exc:
            reason = f"FAISS load error ({exc})"
    else:
        reason = "FAISS index not built"

    snippets: List[str] = []
    sources: List[str] = []
    for md_path in sorted(Path(KNOWLEDGE_BASE_DIR).glob("*.md"))[:2]:
        try:
            text = md_path.read_text(encoding="utf-8").strip()
            snippets.append(text[:450] + ("..." if len(text) > 450 else ""))
            sources.append(md_path.name)
        except Exception:
            continue
    return {"snippets": snippets, "sources": sources, "rag_status": f"Fallback ({reason})"}


def _build_default_query(verdict: str) -> str:
    if verdict == "Synthetic":
        return "voice cloning synthetic speech neural vocoder spectral artifacts high risk security MFA"
    if verdict == "Uncertain":
        return "uncertain deepfake detection audio noise borderline prediction step-up verification"
    return "genuine bonafide human speech detection monitoring identity verification"


def run_rag_pipeline(
    verdict: str,
    confidence: float,
    genuine_prob: float,
    synthetic_prob: float,
    duration_sec: float = 0.0,
    num_windows: int = 1,
) -> Dict[str, Any]:
    """Execute the LangGraph ReAct agent (with deterministic fallback if Gemini is unavailable)."""
    captured_retrieval: Dict[str, Any] = {}
    captured_policy: Dict[str, str] = {}

    @tool
    def search_knowledge_base(query: str) -> str:
        """Search the FAISS voice-security knowledge base for deepfake detection and prevention context."""
        res = _retrieve_from_faiss(query)
        captured_retrieval.update(res)
        return json.dumps(res, indent=2)

    @tool
    def get_security_policy(cnn_verdict: str, p_genuine: float, p_synthetic: float) -> str:
        """Get the deterministic security action and verification policy for the CNN verdict."""
        pol = evaluate_security_policy(cnn_verdict, p_genuine, p_synthetic)
        captured_policy.update(pol)
        return json.dumps(pol, indent=2)

    explanation = ""
    explanation_mode = "fallback"

    if GEMINI_API_KEY:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=GEMINI_MODEL,
                google_api_key=GEMINI_API_KEY,
                temperature=0.2,
            )
            react_agent = create_react_agent(
                model=llm,
                tools=[search_knowledge_base, get_security_policy],
            )
            prompt = (
                "You are the VOICEGUARD AI ReAct security agent.\n"
                "1. First call `search_knowledge_base` to retrieve relevant voice-cloning and Mel-CNN context.\n"
                "2. Call `get_security_policy` with the exact CNN verdict and probabilities below.\n"
                "3. Write a concise 2-paragraph explanation grounded in the retrieved context.\n"
                "RULES: The CNN verdict is AUTHORITATIVE (never override it). "
                "Clearly distinguish synthetic speech detection from speaker identity verification.\n\n"
                f"CNN Verdict: {verdict}\n"
                f"Confidence: {confidence:.1f}%\n"
                f"Genuine Probability: {genuine_prob:.4f}\n"
                f"Synthetic Probability: {synthetic_prob:.4f}\n"
                f"Duration: {duration_sec:.2f}s ({num_windows} window(s))"
            )
            result = react_agent.invoke({"messages": [("user", prompt)]})
            messages = result.get("messages", [])
            if messages:
                final_content = getattr(messages[-1], "content", "")
                if isinstance(final_content, list):
                    final_content = " ".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in final_content
                    )
                explanation = str(final_content).strip()
                if explanation:
                    explanation_mode = "gemini_react"
        except Exception:
            explanation = ""

    # Ensure retrieval & policy are always populated even if Gemini didn't call a tool or failed
    if not captured_retrieval:
        captured_retrieval = _retrieve_from_faiss(_build_default_query(verdict))
    if not captured_policy:
        captured_policy = evaluate_security_policy(verdict, genuine_prob, synthetic_prob)

    if not explanation:
        snippets = captured_retrieval.get("snippets", [])
        sources = captured_retrieval.get("sources", [])
        if verdict == "Synthetic":
            explanation = (
                f"The Mel Spectrogram CNN classified this recording as **AI-Generated / Cloned Voice** "
                f"with **{confidence:.1f}%** confidence (Synthetic: {synthetic_prob * 100:.1f}%, "
                f"Genuine: {genuine_prob * 100:.1f}%). High-probability spoof detections typically reflect "
                f"neural vocoder artifacts, smoothed spectral envelopes, or unnatural high-frequency harmonics."
            )
        elif verdict == "Uncertain":
            explanation = (
                f"The Mel Spectrogram CNN returned an **Uncertain** result (Genuine: "
                f"{genuine_prob * 100:.1f}%, Synthetic: {synthetic_prob * 100:.1f}%). Because the score "
                f"falls near the calibrated decision boundary, background noise or short duration may be "
                f"obscuring acoustic cues."
            )
        else:
            explanation = (
                f"The Mel Spectrogram CNN classified this recording as **Genuine Human Voice** "
                f"with **{confidence:.1f}%** confidence (Genuine: {genuine_prob * 100:.1f}%, "
                f"Synthetic: {synthetic_prob * 100:.1f}%). The log-Mel time-frequency patterns align "
                f"with natural human vocal tract articulation."
            )
        if snippets:
            explanation += f"\n\n**Knowledge Base Context ({', '.join(sources)}):** {snippets[0][:320]}"

    return {
        "verdict": verdict,
        "confidence": float(confidence),
        "genuine_prob": float(genuine_prob),
        "synthetic_prob": float(synthetic_prob),
        "retrieved_snippets": captured_retrieval.get("snippets", []),
        "retrieved_sources": captured_retrieval.get("sources", []),
        "rag_status": captured_retrieval.get("rag_status", "Unknown"),
        "explanation": explanation,
        "explanation_mode": explanation_mode,
        "agent_type": "LangGraph ReAct Agent",
        **captured_policy,
    }
