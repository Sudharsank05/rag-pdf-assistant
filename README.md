# RAG-PDF-Assistant

An end-to-end Retrieval-Augmented Generation (RAG) project for asking grounded questions across PDF documents using **Hugging Face embeddings**, **LangChain**, **ChromaDB** / **FAISS**, **Groq**, and an interactive **Gradio** chatbot UI with automatic PDF upload and indexing.

> Answers are generated strictly from the passages retrieved from the loaded PDF(s) rather than the language model's training data.

## Features

- **Interactive Gradio Chatbot UI** (`huggingface-cromadb-with-groq-llm.ipynb`):
  - **Auto-indexing on PDF upload** — drop or select PDF(s) from the sidebar uploader or the inline **📎 PDF** button beside the chat box; indexing starts automatically with live status feedback (no manual *Index* button).
  - **Replace vs. Add session mode** — replacing creates an isolated in-memory Chroma collection so your saved `./chroma_db` index is never overwritten or locked; uncheck to append multiple PDFs.
  - **Use Default Index** — switch back to the persisted `./chroma_db` index anytime.
  - **Token streaming** — streams responses from Groq in real time.
  - **Source citations** — collapsible **Retrieved Sources & Page Numbers** panel showing filenames, 1-indexed page numbers, distance scores, and text snippets.
  - **Retrieval settings** — adjust `Top-K Chunks`, `Chunk Size`, and `Chunk Overlap` directly in the UI.
- **Persistent Vector Storage** — ChromaDB (`chroma_db/`) in the main notebook, plus a companion FAISS notebook (`faiss/`).
- **Grounded LangChain RAG Pipeline** — uses `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `sentence-transformers/all-MiniLM-L6-v2`, and Groq (`openai/gpt-oss-20b`).

## Tech Stack

| Area | Technology |
|---|---|
| Language | Python 3.10+ |
| PDF Loading | `PyPDFLoader` (`pypdf`, `langchain-community`) |
| Text Splitting | `RecursiveCharacterTextSplitter` (`langchain-text-splitters`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face) |
| Vector Stores | ChromaDB (`chroma_db/`) & FAISS (`faiss/`) |
| LLM | Groq (`openai/gpt-oss-20b`) via `langchain-groq` |
| RAG Orchestration | LangChain |
| Chat UI | Gradio |
| Environment | Jupyter Notebook, `python-dotenv` |

## Architecture

```text
Default Sample PDF (pdfs/)  ─┐
                             ├─► PyPDFLoader ─► Chunking ─► Hugging Face Embeddings
Uploaded PDF(s) in Gradio  ──┘                              (all-MiniLM-L6-v2)
                                                                    │
                                                                    ▼
                                                        ChromaDB / FAISS Vector Store
                                                                    │
                                                          Similarity Search (Top-K)
                                                                    │
                                                                    ▼
                                                    Retrieved Passages + User Question
                                                                    │
                                                                    ▼
                                                        Groq Chat Model (Streaming)
                                                                    │
                                                                    ▼
                                                 Grounded Answer + Source Page Citations
```

## Project Structure

```text
.
├── huggingface-cromadb-with-groq-llm.ipynb   # Main PDF RAG notebook + Gradio UI
├── huggingface-faiss-with-groq-llm.ipynb     # Companion PDF RAG notebook using FAISS
├── pdfs/
│   └── Design of Everyday Things Book.pdf    # Sample PDF
├── chroma_db/                                # Generated ChromaDB index (gitignored)
├── faiss/                                    # Generated FAISS index
├── .gitignore
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Sudharsank05/pdf-retriever-rag.git
cd pdf-retriever-rag
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
python -m pip install jupyter
```

If you plan to run the FAISS notebook (`huggingface-faiss-with-groq-llm.ipynb`), also install `faiss-cpu`:

```bash
python -m pip install faiss-cpu
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
HUGGINGFACE_API_KEY=your_huggingface_api_key
```

`HUGGINGFACE_API_KEY` is optional for the public embedding model (`sentence-transformers/all-MiniLM-L6-v2`). Never commit `.env` or API keys to GitHub.

## Run the Project

Start Jupyter Lab:

```bash
python -m jupyter lab
```

### Main Notebook (ChromaDB + Gradio UI)

Open `huggingface-cromadb-with-groq-llm.ipynb` and run the cells in order:

1. Install and import dependencies.
2. Load the sample PDF from `pdfs/` and split it into chunks.
3. Generate Hugging Face embeddings and persist the vector index in `chroma_db/`.
4. Connect the Groq LLM and build the grounded LangChain RAG chain.
5. Run the final cell to launch the interactive Gradio UI.

### Using the Gradio UI

- **Chat immediately** with the default `chroma_db/` index once launched.
- **Upload any PDF(s)** using the left sidebar uploader or the inline **📎 PDF** button — files are auto-indexed immediately with a live `⏳ Auto-indexing...` status.
- Toggle **Replace current PDF(s)** to either start a fresh isolated session (default) or append new PDFs to the active session.
- Click **Use Default Index** to switch back to the saved `chroma_db/` index.
- Expand **Retrieved Sources & Page Numbers** to inspect the exact passages, page numbers, and distance scores behind each answer.
- Expand **Retrieval Settings** to tune `Top-K Chunks`, `Chunk Size`, and `Chunk Overlap`.

> If you edit or restart the notebook and re-run the final cell, it automatically closes any previous Gradio server in the same kernel (`gr.close_all()`).

### Companion Notebook (FAISS)

Open `huggingface-faiss-with-groq-llm.ipynb` to run the same PDF → Hugging Face embeddings → Groq RAG workflow using a local FAISS index saved in `faiss/`.

## Security & Notes

- `.env`, `.venv/`, caches, and `chroma_db/` are excluded via `.gitignore`.
- Consider adding `faiss/` to `.gitignore` if you do not want to commit generated FAISS index files.
- Do not commit copyrighted PDFs to a public repository.

## Limitations

- Answer quality depends on PDF text extraction quality and chunking parameters.
- Scanned or image-only PDFs require OCR before indexing.
- Uploaded PDF sessions use an in-memory Chroma collection and reset when the kernel restarts.
- Groq inference and initial model downloads require network access.
