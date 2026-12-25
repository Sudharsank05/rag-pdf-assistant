"""Groq streaming RAG pipeline emitting structured NDJSON events."""

import json
import os
from pathlib import Path
import time
from typing import Iterator

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from backend.rag.config import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    PROJECT_ROOT,
)
from backend.rag.vectorstore import store_manager

SYSTEM_PROMPT = (
    "You are RAG-PDF-Assistant, a precise research assistant. "
    "Answer the user's question strictly using the numbered context passages below. "
    "Do not rely on outside knowledge. "
    "Cite supporting passages inline using bracketed numbers like [1] or [2] immediately after the relevant claim. "
    "If the context does not contain enough information to answer, clearly state that you don't know based on the loaded document(s).\n\n"
    "Context:\n{context}"
)

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
])


def _get_groq_api_key() -> str:
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add GROQ_API_KEY=<your_key> to your .env file."
        )
    return api_key


def _source_name(doc: Document) -> str:
    raw = doc.metadata.get("source_name") or doc.metadata.get("source") or "Document"
    return Path(str(raw)).name


def _serialize_sources(results: list[tuple[Document, float]]) -> list[dict]:
    items = []
    for idx, (doc, score) in enumerate(results, start=1):
        raw_page = doc.metadata.get("page")
        page = int(raw_page) + 1 if raw_page is not None else None
        distance = float(score)
        # Convert L2 distance (lower is better) into a smooth 0..100 visual relevance score.
        relevance = round(max(0.0, min(100.0, (1.0 / (1.0 + max(0.0, distance))) * 100.0)), 1)
        snippet = " ".join(doc.page_content.strip().split())
        if len(snippet) > 420:
            snippet = snippet[:420].rstrip() + "..."
        items.append({
            "id": idx,
            "source": _source_name(doc),
            "page": page,
            "distance": round(distance, 4),
            "relevance": relevance,
            "snippet": snippet,
        })
    return items


def _build_context(results: list[tuple[Document, float]]) -> str:
    blocks = []
    for idx, (doc, _) in enumerate(results, start=1):
        raw_page = doc.metadata.get("page")
        page_str = f" · p. {int(raw_page) + 1}" if raw_page is not None else ""
        blocks.append(f"[{idx}] {_source_name(doc)}{page_str}\n{doc.page_content}")
    return "\n\n".join(blocks)


def _ndjson(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def stream_chat_events(
    question: str,
    engine: str = "chroma",
    model_name: str = DEFAULT_GROQ_MODEL,
    top_k: int = DEFAULT_TOP_K,
    temperature: float = DEFAULT_TEMPERATURE,
) -> Iterator[str]:
    """Yield NDJSON lines: sources -> token* -> done (or error)."""
    total_start = time.perf_counter()

    try:
        api_key = _get_groq_api_key()
        retrieval_start = time.perf_counter()
        results, mode = store_manager.retrieve(engine=engine, query=question, k=top_k)
        retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000)
        sources = _serialize_sources(results)

        # Include refreshed engine status (e.g., exact FAISS chunk count once loaded)
        engine_status = store_manager.get_engine_status(engine)
        yield _ndjson({
            "type": "sources",
            "sources": sources,
            "retrieval_ms": retrieval_ms,
            "engine": engine,
            "mode": mode,
            "model": model_name,
            "engine_status": engine_status,
        })

        if not results:
            yield _ndjson({
                "type": "token",
                "content": "I couldn't find any relevant passages in the loaded document(s).",
            })
            yield _ndjson({
                "type": "done",
                "total_ms": round((time.perf_counter() - total_start) * 1000),
                "generation_ms": 0,
            })
            return

        gen_start = time.perf_counter()
        context = _build_context(results)
        messages = RAG_PROMPT.format_messages(context=context, question=question)
        llm = ChatGroq(
            groq_api_key=api_key,
            model_name=model_name,
            temperature=temperature,
        )

        emitted = False
        for chunk in llm.stream(messages):
            content = chunk.content
            if isinstance(content, str) and content:
                emitted = True
                yield _ndjson({"type": "token", "content": content})
            elif isinstance(content, list):
                text = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
                if text:
                    emitted = True
                    yield _ndjson({"type": "token", "content": text})

        if not emitted:
            yield _ndjson({
                "type": "token",
                "content": "I don't know based on the loaded document(s).",
            })

        generation_ms = round((time.perf_counter() - gen_start) * 1000)
        total_ms = round((time.perf_counter() - total_start) * 1000)
        yield _ndjson({
            "type": "done",
            "total_ms": total_ms,
            "generation_ms": generation_ms,
            "retrieval_ms": retrieval_ms,
        })
    except Exception as exc:
        yield _ndjson({"type": "error", "message": str(exc)})
