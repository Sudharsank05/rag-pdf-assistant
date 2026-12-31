"""PDF loading and recursive text chunking utilities."""

from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.rag.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE


class PdfReadError(ValueError):
    """An uploaded PDF cannot be used; the message is safe to show to the user."""


def load_and_split_pdfs(
    file_entries: Iterable[tuple[Path, str]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[Document], list[str], int]:
    """Load (temp_path, display_name) PDF pairs and split into chunks.

    Returns (chunks, unique_source_names, total_pages).
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    all_docs: list[Document] = []
    names: list[str] = []
    total_pages = 0

    for temp_path, display_name in file_entries:
        safe_name = Path(display_name).name or "document.pdf"
        loader = PyPDFLoader(str(temp_path))
        try:
            docs = loader.load()
        except Exception as exc:
            raise PdfReadError(
                f"'{safe_name}' could not be opened. It may be damaged or password-protected."
            ) from exc
        total_pages += len(docs)
        for doc in docs:
            doc.metadata["source_name"] = safe_name
        all_docs.extend(docs)
        names.append(safe_name)

    if not all_docs or not any(doc.page_content.strip() for doc in all_docs):
        raise PdfReadError(
            "No readable text was found in the uploaded PDF(s). "
            "Scanned PDFs need text recognition (OCR) first."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(all_docs)
    return chunks, sorted(set(names)), total_pages
