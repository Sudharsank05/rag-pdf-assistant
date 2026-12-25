"""Central configuration constants for the RAG backend."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
FAISS_DIR = PROJECT_ROOT / "faiss"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

GROQ_MODELS = [
    {"id": "openai/gpt-oss-20b", "label": "GPT-OSS 20B (Groq)"},
    {"id": "llama-3.1-8b-instant", "label": "Llama 3.1 8B Instant"},
    {"id": "llama-3.3-70b-versatile", "label": "Llama 3.3 70B Versatile"},
]
DEFAULT_GROQ_MODEL = GROQ_MODELS[0]["id"]

SUPPORTED_ENGINES = ("chroma", "faiss")
DEFAULT_ENGINE = "chroma"

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 4
DEFAULT_TEMPERATURE = 0.2

MAX_UPLOAD_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB per PDF
MAX_FILES_PER_UPLOAD = 10
