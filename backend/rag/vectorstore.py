"""Session-safe vector store manager for ChromaDB and FAISS.

Uploaded PDFs are indexed into in-memory stores that belong to one visitor, so
visitors never see each other's documents and the persisted default indexes in
./chroma_db and ./faiss are never overwritten.
"""

from pathlib import Path
import sqlite3
import threading
import time
import uuid
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from backend.rag.config import (
    CHROMA_DIR,
    DEFAULT_TOP_K,
    FAISS_DIR,
    MAX_SESSIONS,
    SESSION_TTL_SECONDS,
    SUPPORTED_ENGINES,
)
from backend.rag.embeddings import get_embeddings


def _validate_engine(engine: str) -> str:
    normalized = (engine or "chroma").strip().lower()
    if normalized not in SUPPORTED_ENGINES:
        raise ValueError(f"Unsupported engine '{engine}'. Choose 'chroma' or 'faiss'.")
    return normalized


def _chroma_default_exists() -> bool:
    return (CHROMA_DIR / "chroma.sqlite3").exists()


def _faiss_default_exists() -> bool:
    return (FAISS_DIR / "index.faiss").exists() and (FAISS_DIR / "index.pkl").exists()


def _peek_chroma_sqlite() -> tuple[list[str], int]:
    """Read default ChromaDB source names and chunk count without loading PyTorch."""
    db_file = CHROMA_DIR / "chroma.sqlite3"
    if not db_file.exists():
        return [], 0
    try:
        conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM embeddings")
            count = int(cur.fetchone()[0])
            cur.execute(
                "SELECT DISTINCT string_value FROM embedding_metadata "
                "WHERE key IN ('source_name', 'source') AND string_value IS NOT NULL"
            )
            sources = sorted({Path(row[0]).name for row in cur.fetchall() if row[0]})
            return sources, count
        finally:
            conn.close()
    except Exception:
        return [], 0


def _peek_faiss_metadata() -> tuple[list[str], int]:
    """Inspect default FAISS index size on disk without deserializing embeddings."""
    if not _faiss_default_exists():
        return [], 0
    # Exact doc count is populated once the store is lazily loaded into memory.
    return [], -1


def _search_unique(
    store: Chroma | FAISS, query: str, k: int
) -> list[tuple[Document, float]]:
    """Return the k best distinct passages, even if a PDF was indexed more than once."""
    fetch = k * 2
    while True:
        results = store.similarity_search_with_score(query, k=fetch)
        unique: dict[tuple, tuple[Document, float]] = {}
        for doc, score in results:
            source = Path(str(doc.metadata.get("source_name") or doc.metadata.get("source"))).name
            unique.setdefault((source, doc.metadata.get("page"), doc.page_content), (doc, score))
        if len(unique) >= k or len(results) < fetch or fetch >= k * 32:
            return list(unique.values())[:k]
        fetch *= 2


class _Session:
    """One visitor's uploaded indexes. Hold `lock` while using `entries`."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.entries: dict[str, dict[str, Any]] = {}
        self.last_used = time.monotonic()

    def drop(self, engine: str) -> None:
        with self.lock:
            entry = self.entries.pop(engine, None)
            if entry and engine == "chroma":
                # In-memory Chroma collections stay allocated until deleted.
                entry["store"].delete_collection()


class VectorStoreManager:
    """Thread-safe holder for the default stores and each visitor's uploaded stores."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._defaults: dict[str, Chroma | FAISS | None] = {"chroma": None, "faiss": None}
        self._sessions: dict[str, _Session] = {}
        # Created once here because Chroma's startup fails if several uploads trigger it together.
        self._chroma_client = chromadb.EphemeralClient()
        self._default_meta: dict[str, dict[str, Any]] = {}
        self._refresh_default_meta()

    def _refresh_default_meta(self) -> None:
        c_sources, c_chunks = _peek_chroma_sqlite()
        self._default_meta["chroma"] = {
            "exists": _chroma_default_exists(),
            "sources": c_sources,
            "chunks": c_chunks,
        }
        f_sources, f_chunks = _peek_faiss_metadata()
        self._default_meta["faiss"] = {
            "exists": _faiss_default_exists(),
            "sources": f_sources,
            "chunks": f_chunks,
        }

    def _extract_meta_from_store(
        self, engine: str, store: Chroma | FAISS
    ) -> tuple[list[str], int]:
        try:
            if engine == "chroma":
                data = store.get(include=["metadatas"])
                ids = data.get("ids") or []
                metas = data.get("metadatas") or []
            else:
                docs = list(store.docstore._dict.values())
                ids = [None] * len(docs)
                metas = [d.metadata for d in docs]

            sources = sorted({
                Path(str(m.get("source_name") or m.get("source"))).name
                for m in metas
                if m and (m.get("source_name") or m.get("source"))
            })
            return sources, len(ids)
        except Exception:
            return [], 0

    def _load_default_unlocked(self, engine: str) -> Chroma | FAISS | None:
        if self._defaults[engine] is not None:
            return self._defaults[engine]

        if engine == "chroma":
            if not _chroma_default_exists():
                return None
            store = Chroma(
                persist_directory=str(CHROMA_DIR),
                embedding_function=get_embeddings(),
            )
        else:
            if not _faiss_default_exists():
                return None
            store = FAISS.load_local(
                str(FAISS_DIR),
                embeddings=get_embeddings(),
                allow_dangerous_deserialization=True,
            )

        self._defaults[engine] = store
        sources, chunks = self._extract_meta_from_store(engine, store)
        self._default_meta[engine] = {
            "exists": True,
            "sources": sources,
            "chunks": chunks,
        }
        return store

    def _get_session(self, session_id: str | None, create: bool = False) -> _Session | None:
        """Return the visitor's session, dropping expired and excess ones."""
        now = time.monotonic()
        with self._lock:
            removed = [
                self._sessions.pop(sid)
                for sid, s in list(self._sessions.items())
                if now - s.last_used > SESSION_TTL_SECONDS
            ]
            session = self._sessions.get(session_id) if session_id else None
            if session is None and create and session_id:
                while len(self._sessions) >= MAX_SESSIONS:
                    oldest = min(self._sessions, key=lambda sid: self._sessions[sid].last_used)
                    removed.append(self._sessions.pop(oldest))
                session = self._sessions[session_id] = _Session()
            if session is not None:
                session.last_used = now
        for old in removed:
            for engine in SUPPORTED_ENGINES:
                old.drop(engine)
        return session

    def index_chunks(
        self,
        engine: str,
        chunks: list[Document],
        source_names: list[str],
        session_id: str,
        replace: bool = True,
    ) -> dict[str, Any]:
        """Index chunks into the visitor's own store (replacing or appending)."""
        key = _validate_engine(engine)
        if not chunks:
            raise ValueError("No text chunks were produced from the uploaded PDF(s).")

        emb = get_embeddings()
        session = self._get_session(session_id, create=True)
        if session is None:
            raise ValueError("A session ID is required to index documents.")
        with session.lock:
            entry = session.entries.get(key)
            if replace or entry is None:
                if key == "chroma":
                    store: Chroma | FAISS = Chroma.from_documents(
                        documents=chunks,
                        embedding=emb,
                        collection_name=f"session_{uuid.uuid4().hex}",
                        client=self._chroma_client,
                    )
                else:
                    store = FAISS.from_documents(chunks, emb)
                session.drop(key)
                entry = session.entries[key] = {
                    "store": store,
                    "sources": sorted(set(source_names)),
                    "chunks": len(chunks),
                }
            else:
                entry["store"].add_documents(chunks)
                entry["sources"] = sorted(set(entry["sources"]) | set(source_names))
                entry["chunks"] += len(chunks)

            return {
                "engine": key,
                "mode": "session",
                "added_chunks": len(chunks),
                "total_chunks": entry["chunks"],
                "sources": list(entry["sources"]),
            }

    def reset_engine(self, engine: str, session_id: str | None = None) -> dict[str, Any]:
        """Drop the visitor's uploaded store and revert to the default saved index."""
        key = _validate_engine(engine)
        session = self._get_session(session_id)
        if session is not None:
            session.drop(key)
        return self.get_engine_status(key, session_id)

    def get_engine_status(self, engine: str, session_id: str | None = None) -> dict[str, Any]:
        """Return lightweight status metadata for an engine without forcing model load."""
        key = _validate_engine(engine)
        default_meta = self._default_meta[key]
        status = {
            "engine": key,
            "label": "ChromaDB" if key == "chroma" else "FAISS",
            "mode": "default" if default_meta["exists"] else "empty",
            "ready": bool(default_meta["exists"]),
            "has_default": bool(default_meta["exists"]),
            "sources": list(default_meta["sources"]),
            "chunks": int(default_meta["chunks"]),
            "index_path": f"./{'chroma_db' if key == 'chroma' else 'faiss'}",
        }
        session = self._get_session(session_id)
        if session is not None:
            with session.lock:
                entry = session.entries.get(key)
                if entry is not None:
                    status.update(
                        mode="session",
                        ready=True,
                        sources=list(entry["sources"]),
                        chunks=int(entry["chunks"]),
                        index_path="in-memory session",
                    )
        return status

    def get_all_status(self, session_id: str | None = None) -> dict[str, dict[str, Any]]:
        return {
            "chroma": self.get_engine_status("chroma", session_id),
            "faiss": self.get_engine_status("faiss", session_id),
        }

    def retrieve(
        self,
        engine: str,
        query: str,
        k: int = DEFAULT_TOP_K,
        session_id: str | None = None,
    ) -> tuple[list[tuple[Document, float]], str]:
        key = _validate_engine(engine)
        session = self._get_session(session_id)
        if session is not None:
            with session.lock:
                entry = session.entries.get(key)
                if entry is not None:
                    return _search_unique(entry["store"], query, int(k)), "session"

        with self._lock:
            store = self._load_default_unlocked(key)
        if store is None:
            raise FileNotFoundError(
                f"No {key.upper()} index is loaded yet. Upload a PDF to start chatting."
            )
        return _search_unique(store, query, int(k)), "default"


store_manager = VectorStoreManager()
