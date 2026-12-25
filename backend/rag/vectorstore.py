"""Session-safe vector store manager for ChromaDB and FAISS.

Uploaded PDFs are indexed into isolated session stores (unless appended), so the
persisted default indexes in ./chroma_db and ./faiss are never overwritten.
"""

from pathlib import Path
import sqlite3
import threading
import uuid
from typing import Any

from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from backend.rag.config import (
    CHROMA_DIR,
    DEFAULT_TOP_K,
    FAISS_DIR,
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


class VectorStoreManager:
    """Thread-safe holder for default and uploaded-session vector stores."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._defaults: dict[str, Chroma | FAISS | None] = {"chroma": None, "faiss": None}
        self._sessions: dict[str, dict[str, Any] | None] = {"chroma": None, "faiss": None}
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

    def get_active_store(self, engine: str) -> tuple[Chroma | FAISS | None, str]:
        """Return (active_store, mode_label) for the requested engine."""
        key = _validate_engine(engine)
        with self._lock:
            session = self._sessions[key]
            if session is not None:
                return session["store"], "session"
            store = self._load_default_unlocked(key)
            return store, "default" if store is not None else "empty"

    def index_chunks(
        self,
        engine: str,
        chunks: list[Document],
        source_names: list[str],
        replace: bool = True,
    ) -> dict[str, Any]:
        """Index chunks into an isolated session store (replacing or appending)."""
        key = _validate_engine(engine)
        if not chunks:
            raise ValueError("No text chunks were produced from the uploaded PDF(s).")

        emb = get_embeddings()
        with self._lock:
            session = self._sessions[key]

            if replace or session is None:
                if key == "chroma":
                    store: Chroma | FAISS = Chroma.from_documents(
                        documents=chunks,
                        embedding=emb,
                        collection_name=f"session_{uuid.uuid4().hex[:8]}",
                    )
                else:
                    store = FAISS.from_documents(chunks, emb)

                # If appending when no session exists yet, start from a fresh clone of uploaded docs
                # so the persisted default index on disk stays pristine.
                self._sessions[key] = {
                    "store": store,
                    "sources": sorted(set(source_names)),
                    "chunks": len(chunks),
                }
                mode = "session"
            else:
                session["store"].add_documents(chunks)
                session["sources"] = sorted(set(session["sources"]) | set(source_names))
                session["chunks"] += len(chunks)
                mode = "session"

            current = self._sessions[key]
            return {
                "engine": key,
                "mode": mode,
                "added_chunks": len(chunks),
                "total_chunks": current["chunks"],
                "sources": list(current["sources"]),
            }

    def reset_engine(self, engine: str) -> dict[str, Any]:
        """Drop the uploaded session store and revert to the default saved index."""
        key = _validate_engine(engine)
        with self._lock:
            self._sessions[key] = None
        return self.get_engine_status(key)

    def get_engine_status(self, engine: str) -> dict[str, Any]:
        """Return lightweight status metadata for an engine without forcing model load."""
        key = _validate_engine(engine)
        with self._lock:
            session = self._sessions[key]
            default_meta = self._default_meta[key]
            if session is not None:
                return {
                    "engine": key,
                    "label": "ChromaDB" if key == "chroma" else "FAISS",
                    "mode": "session",
                    "ready": True,
                    "has_default": default_meta["exists"],
                    "sources": list(session["sources"]),
                    "chunks": int(session["chunks"]),
                    "index_path": "in-memory session",
                }
            return {
                "engine": key,
                "label": "ChromaDB" if key == "chroma" else "FAISS",
                "mode": "default" if default_meta["exists"] else "empty",
                "ready": bool(default_meta["exists"]),
                "has_default": bool(default_meta["exists"]),
                "sources": list(default_meta["sources"]),
                "chunks": int(default_meta["chunks"]),
                "index_path": f"./{'chroma_db' if key == 'chroma' else 'faiss'}",
            }

    def get_all_status(self) -> dict[str, dict[str, Any]]:
        return {
            "chroma": self.get_engine_status("chroma"),
            "faiss": self.get_engine_status("faiss"),
        }

    def retrieve(
        self, engine: str, query: str, k: int = DEFAULT_TOP_K
    ) -> tuple[list[tuple[Document, float]], str]:
        store, mode = self.get_active_store(engine)
        if store is None:
            raise FileNotFoundError(
                f"No {engine.upper()} index is loaded yet. Upload a PDF to start chatting."
            )
        results = store.similarity_search_with_score(query, k=int(k))
        return results, mode


store_manager = VectorStoreManager()
