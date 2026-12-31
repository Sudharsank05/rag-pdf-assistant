"""FastAPI server for the RAG-PDF-Assistant HTML/CSS/JS workbench."""

import os
from pathlib import Path
import tempfile
from typing import Annotated, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.rag.chain import stream_chat_events
from backend.rag.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_ENGINE,
    DEFAULT_GROQ_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    FRONTEND_DIR,
    GROQ_MODELS,
    MAX_FILES_PER_UPLOAD,
    MAX_UPLOAD_SIZE_BYTES,
    PROJECT_ROOT,
)
from backend.rag.loaders import PdfReadError, load_and_split_pdfs
from backend.rag.vectorstore import store_manager

load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

app = FastAPI(
    title="RAG-PDF-Assistant",
    description="Document Intelligence Workbench powered by Hugging Face, ChromaDB/FAISS, and Groq.",
    version="1.0.0",
)


# Random ID made by each browser tab. It keeps one visitor's uploads apart from another's.
SessionId = Annotated[str | None, Header(alias="X-Session-ID", pattern=r"^[A-Za-z0-9_-]{16,64}$")]


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    engine: Literal["chroma", "faiss"] = DEFAULT_ENGINE
    model: str = DEFAULT_GROQ_MODEL
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=12)
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=1.0)


class ResetRequest(BaseModel):
    engine: Literal["chroma", "faiss"] = DEFAULT_ENGINE


@app.get("/api/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "groq_key_configured": bool(os.getenv("GROQ_API_KEY")),
    }


@app.get("/api/status")
def get_status(session_id: SessionId = None) -> dict:
    return {
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "models": GROQ_MODELS,
        "default_model": DEFAULT_GROQ_MODEL,
        "default_engine": DEFAULT_ENGINE,
        "groq_key_configured": bool(os.getenv("GROQ_API_KEY")),
        "defaults": {
            "top_k": DEFAULT_TOP_K,
            "chunk_size": DEFAULT_CHUNK_SIZE,
            "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
            "temperature": DEFAULT_TEMPERATURE,
        },
        "engines": store_manager.get_all_status(session_id),
    }


@app.post("/api/upload")
async def upload_pdfs(
    files: list[UploadFile] = File(...),
    engine: Literal["chroma", "faiss"] = Form(DEFAULT_ENGINE),
    replace: bool = Form(True),
    chunk_size: int = Form(DEFAULT_CHUNK_SIZE),
    chunk_overlap: int = Form(DEFAULT_CHUNK_OVERLAP),
    session_id: SessionId = None,
) -> dict:
    if not session_id:
        raise HTTPException(status_code=400, detail="The X-Session-ID header is required to upload.")
    if not files:
        raise HTTPException(status_code=400, detail="No PDF files were uploaded.")
    if len(files) > MAX_FILES_PER_UPLOAD:
        raise HTTPException(
            status_code=400,
            detail=f"Upload up to {MAX_FILES_PER_UPLOAD} PDFs at a time.",
        )
    if chunk_size < 200 or chunk_size > 3000:
        raise HTTPException(status_code=400, detail="Chunk size must be between 200 and 3000.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=400,
            detail="Chunk overlap must be non-negative and smaller than chunk size.",
        )

    temp_entries: list[tuple[Path, str]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="rag_pdf_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            for idx, upload in enumerate(files):
                filename = Path(upload.filename or f"document_{idx}.pdf").name
                if not filename.lower().endswith(".pdf"):
                    raise HTTPException(
                        status_code=400,
                        detail=f"'{filename}' is not a PDF file.",
                    )
                content = await upload.read()
                if not content:
                    raise HTTPException(
                        status_code=400,
                        detail=f"'{filename}' is empty.",
                    )
                if len(content) > MAX_UPLOAD_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"'{filename}' exceeds the 25 MB limit.",
                    )
                dest = tmp_path / f"{idx}_{filename}"
                dest.write_bytes(content)
                temp_entries.append((dest, filename))

            chunks, source_names, total_pages = await run_in_threadpool(
                load_and_split_pdfs,
                temp_entries,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            result = await run_in_threadpool(
                store_manager.index_chunks,
                session_id=session_id,
                engine=engine,
                chunks=chunks,
                source_names=source_names,
                replace=replace,
            )
            result["total_pages"] = total_pages
            result["uploaded_files"] = source_names
            result["engines"] = await run_in_threadpool(
                store_manager.get_all_status, session_id
            )
            return result
    except HTTPException:
        raise
    except PdfReadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/reset")
def reset_index(payload: ResetRequest, session_id: SessionId = None) -> dict:
    updated = store_manager.reset_engine(payload.engine, session_id)
    return {
        "status": "reset",
        "engine": payload.engine,
        "engine_status": updated,
        "engines": store_manager.get_all_status(session_id),
    }


@app.post("/api/chat")
def chat(payload: ChatRequest, session_id: SessionId = None) -> StreamingResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    allowed_models = {m["id"] for m in GROQ_MODELS}
    model_name = payload.model if payload.model in allowed_models else DEFAULT_GROQ_MODEL

    return StreamingResponse(
        stream_chat_events(
            question=question,
            engine=payload.engine,
            model_name=model_name,
            top_k=payload.top_k,
            temperature=payload.temperature,
            session_id=session_id,
        ),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_file))
