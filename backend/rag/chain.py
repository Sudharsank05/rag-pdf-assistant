"""Groq streaming RAG pipeline emitting structured NDJSON events."""

import json
import os
from pathlib import Path
import re
import time
from typing import Iterator

from dotenv import load_dotenv
from groq import AuthenticationError, RateLimitError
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
    "Answer the user's question strictly using the context below. "
    "Do not rely on outside knowledge. "
    "Cite supporting passages inline using bracketed numbers like [1] or [2] immediately after the relevant claim. "
    "Always use plain square brackets for citations, never other bracket styles. "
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


def _document_details(results: list[tuple[Document, float]]) -> str:
    """List each retrieved PDF's title and author, which passage search often misses."""
    lines: dict[str, str] = {}
    for doc, _ in results:
        name = _source_name(doc)
        fields = [
            f"{label}: {' '.join(str(doc.metadata[key]).split())[:200]}"
            for label, key in (("title", "title"), ("author", "author"))
            if str(doc.metadata.get(key) or "").strip()
        ]
        if fields and name not in lines:
            lines[name] = f"- {name}: " + "; ".join(fields)
    return "\n".join(lines.values())


def _build_context(results: list[tuple[Document, float]]) -> str:
    blocks = []
    for idx, (doc, _) in enumerate(results, start=1):
        raw_page = doc.metadata.get("page")
        page_str = f" · p. {int(raw_page) + 1}" if raw_page is not None else ""
        blocks.append(f"[{idx}] {_source_name(doc)}{page_str}\n{doc.page_content}")
    details = _document_details(results)
    if details:
        # Placed last and scoped tightly, so the model still cites passages for everything else.
        blocks.append(
            "File properties. Use these only if the question asks for a document's title or author, "
            "and then say the answer comes from the file properties. Otherwise ignore them and "
            "never mention them; facts from the numbered passages always need a [n] citation.\n"
            + details
        )
    return "\n\n".join(blocks)


class CitationNormalizer:
    """Rewrite citations such as 【1】 or 【1†source】 to [1] in streamed text.

    A citation can be split across tokens, so text after an opening bracket is
    held back until the bracket closes.
    """

    _MAX_HELD = 60

    def __init__(self) -> None:
        self._held = ""

    @staticmethod
    def _convert(match: re.Match) -> str:
        numbers = re.match(r"\s*(\d{1,2}(?:\s*,\s*\d{1,2})*)\s*(?:†.*)?$", match.group(1))
        if not numbers:
            return match.group(0)
        return "".join(f"[{n}]" for n in re.findall(r"\d+", numbers.group(1)))

    def feed(self, text: str) -> str:
        text = re.sub(r"【([^【】]*)】", self._convert, self._held + text)
        self._held = ""
        start = text.rfind("【")
        if start != -1 and "】" not in text[start:] and len(text) - start <= self._MAX_HELD:
            self._held = text[start:]
            text = text[:start]
        return text

    def flush(self) -> str:
        held, self._held = self._held, ""
        return held


def _ndjson(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def stream_chat_events(
    question: str,
    engine: str = "chroma",
    model_name: str = DEFAULT_GROQ_MODEL,
    top_k: int = DEFAULT_TOP_K,
    temperature: float = DEFAULT_TEMPERATURE,
    session_id: str | None = None,
) -> Iterator[str]:
    """Yield NDJSON lines: sources -> token* -> done (or error)."""
    total_start = time.perf_counter()

    try:
        api_key = _get_groq_api_key()
        retrieval_start = time.perf_counter()
        results, mode = store_manager.retrieve(
            engine=engine, query=question, k=top_k, session_id=session_id
        )
        retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000)
        sources = _serialize_sources(results)

        # Include refreshed engine status (e.g., exact FAISS chunk count once loaded)
        engine_status = store_manager.get_engine_status(engine, session_id)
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
        citations = CitationNormalizer()
        for chunk in llm.stream(messages):
            content = chunk.content
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            text = citations.feed(content or "")
            if text:
                emitted = True
                yield _ndjson({"type": "token", "content": text})

        rest = citations.flush()
        if rest:
            emitted = True
            yield _ndjson({"type": "token", "content": rest})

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
    except AuthenticationError:
        yield _ndjson({
            "type": "error",
            "message": "Groq rejected the API key. Check GROQ_API_KEY in your .env file, then restart the app.",
        })
    except RateLimitError:
        yield _ndjson({
            "type": "error",
            "message": "The AI service is busy or has reached its usage limit. Please try again in a minute.",
        })
    except Exception as exc:
        yield _ndjson({"type": "error", "message": str(exc)})
