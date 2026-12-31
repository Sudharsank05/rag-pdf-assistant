"""Central configuration constants for the RAG backend."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
FAISS_DIR = PROJECT_ROOT / "faiss"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

GROQ_MODELS = [
    {"id": "openai/gpt-oss-20b", "label": "GPT-OSS 20B (Groq)"},
    {"id": "openai/gpt-oss-120b", "label": "GPT-OSS 120B (Groq)"},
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

# Uploaded documents live in memory, separately for each visitor.
SESSION_TTL_SECONDS = 2 * 60 * 60  # Drop a visitor's documents after 2 idle hours
MAX_SESSIONS = 50  # Beyond this, the longest-idle visitor's documents are dropped
