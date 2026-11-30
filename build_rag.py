"""Build and persist the FAISS vector store from the VOICEGUARD AI knowledge base."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import EMBEDDING_MODEL_NAME, FAISS_INDEX_DIR, KNOWLEDGE_BASE_DIR


def build_vector_store(
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
    index_dir: Path = FAISS_INDEX_DIR,
) -> int:
    """Load markdown knowledge base documents, chunk, embed, and save FAISS index."""
    md_files = sorted(Path(kb_dir).glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No markdown documents found in '{kb_dir}'.")

    documents = []
    for md_path in md_files:
        loader = TextLoader(str(md_path), encoding="utf-8")
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = md_path.name
        documents.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(documents)

    print(f"[VOICEGUARD] Loaded {len(md_files)} docs -> {len(chunks)} chunks.")
    print(f"[VOICEGUARD] Loading embedding model '{EMBEDDING_MODEL_NAME}'...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    vector_store = FAISS.from_documents(chunks, embeddings)
    index_dir.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(index_dir))
    print(f"[VOICEGUARD] Saved FAISS index to '{index_dir}'.")
    return len(chunks)


def main() -> int:
    try:
        build_vector_store()
        return 0
    except Exception as exc:
        print(f"[ERROR] Failed to build FAISS index: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
