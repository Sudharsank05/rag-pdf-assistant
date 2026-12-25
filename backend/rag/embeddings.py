"""Lazy singleton loader for Hugging Face sentence-transformer embeddings."""

import threading
from langchain_huggingface import HuggingFaceEmbeddings

from backend.rag.config import DEFAULT_EMBEDDING_MODEL

_lock = threading.Lock()
_embeddings_instance: HuggingFaceEmbeddings | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Return the cached HuggingFaceEmbeddings instance, loading it on first use."""
    global _embeddings_instance
    if _embeddings_instance is not None:
        return _embeddings_instance
    with _lock:
        if _embeddings_instance is None:
            _embeddings_instance = HuggingFaceEmbeddings(
                model_name=DEFAULT_EMBEDDING_MODEL
            )
    return _embeddings_instance
