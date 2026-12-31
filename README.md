# RAG-PDF-Assistant

A **Document Intelligence Workbench** for asking grounded questions across PDF documents — built with a **FastAPI** backend, a custom **HTML / CSS / JS** three-pane research UI, **Hugging Face embeddings**, dual **ChromaDB / FAISS** vector engines, and **Groq** token streaming.

> Answers are strictly grounded in retrieved PDF passages and include **clickable inline citations (`[1]`, `[2]`)** linked to exact source pages and similarity scores.

**This is a public demo.** Run it with your own PDFs using the steps in [Run Locally](#run-locally). Never commit private documents or API keys.

## Highlights

- **Custom Editorial Workbench UI (`frontend/`):** Zero-build HTML5, CSS3, and vanilla ES6 JavaScript featuring warm archival light mode & precision dark mode.
- **Auto-Indexing PDF Upload:** Drag & drop PDF(s) into the left rail (or click the inline attach icon) to parse, chunk, and embed automatically — no manual *Index* button.
- **Dual Vector Store Switcher:** Toggle live between **ChromaDB** and **FAISS** in the sidebar with isolated session indexes (so your persisted default indexes on disk are never overwritten).
- **Click-to-Inspect Citations:** Inline `[1]` badges inside streamed answers open and highlight the exact retrieved passage, 1-indexed page number, and distance/relevance bar in the **Evidence Inspector**.
- **Live Pipeline Telemetry:** Real-time breakdown of vector retrieval latency, Groq generation latency, total time, active model, and chunking parameters.
- **Deployment-Ready:** Includes a `Dockerfile` configured for **Hugging Face Spaces (Docker SDK)** on port `7860`, file-size validation (25 MB/PDF), and safe env-based API key handling.
- **Exploration Notebooks Included:** Keep experimenting in Jupyter with both ChromaDB (+ Gradio UI) and FAISS notebooks.

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | HTML5, CSS3, Vanilla JS (zero build step) |
| Backend API | FastAPI, Uvicorn, NDJSON Streaming |
| PDF Processing | `PyPDFLoader` (`pypdf`), `RecursiveCharacterTextSplitter` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face, lazy singleton) |
| Vector Stores | ChromaDB & FAISS (switchable live) |
| LLM | Groq (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`) |
| RAG Framework | LangChain |
| Deployment | Docker (Hugging Face Spaces compatible) |

## Project Structure

```text
.
├── backend/
│   ├── __init__.py
│   ├── main.py                              # FastAPI routes + static serving
│   └── rag/
│       ├── __init__.py
│       ├── config.py                        # Paths, models, limits, defaults
│       ├── embeddings.py                    # Cached HuggingFaceEmbeddings loader
│       ├── loaders.py                       # PDF loading & recursive chunking
│       ├── vectorstore.py                   # ChromaDB / FAISS session manager
│       └── chain.py                         # Groq NDJSON streaming + citations
├── frontend/
│   ├── index.html                           # Three-pane workbench markup
│   ├── styles.css                           # Light/dark editorial design system
│   └── app.js                               # Auto-upload, streaming, citations
├── huggingface-cromadb-with-groq-llm.ipynb  # ChromaDB + Gradio notebook
├── huggingface-faiss-with-groq-llm.ipynb    # FAISS notebook
├── pdfs/                                    # Put your own PDFs here for the notebooks (gitignored)
├── chroma_db/                               # Persisted ChromaDB index (gitignored)
├── faiss/                                   # Persisted FAISS index (gitignored)
├── Dockerfile                               # Ready for HF Spaces / cloud deploy
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Run Locally

You need **Python 3.11–3.13** (on a Mac: Apple silicon with macOS 15 or newer), a free [Groq API key](https://console.groq.com/keys) and your own text-based PDFs. No documents or indexes are included.

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/Sudharsank05/rag-pdf-assistant.git
cd rag-pdf-assistant

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env             # Windows: copy .env.example .env
```

Edit `.env` and add your Groq API key:

```dotenv
GROQ_API_KEY=your_groq_api_key_here
HUGGINGFACE_API_KEY=your_huggingface_api_key_here
```

`HUGGINGFACE_API_KEY` is optional for the public embedding model (`sentence-transformers/all-MiniLM-L6-v2`).

### 3. Launch the Web UI

```bash
uvicorn backend.main:app --reload
```

Open **`http://127.0.0.1:8000`** in your browser, then:

1. Drop your PDF into the left panel and wait for the "Indexed" message.
2. Ask a question.
3. Click a citation such as `[1]` to see the passage and page.

The first upload takes longer because it downloads the embedding model (about 90 MB). Scanned PDFs need text recognition (OCR) first. Free Groq accounts have daily request limits.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check and Groq key status |
| `GET` | `/api/status` | Models, defaults, and ChromaDB/FAISS index status |
| `POST` | `/api/upload` | Auto-index uploaded PDF(s) (`replace` or `append`) |
| `POST` | `/api/chat` | NDJSON stream emitting `sources` → `token`* → `done` |
| `POST` | `/api/reset` | Revert active engine back to its default saved index |

Send an `X-Session-ID` header (16–64 letters, digits, `-` or `_`) with every request. Uploads require it, and each ID only sees its own documents. Use a long random value and keep it private. Uploaded documents stay in memory and are dropped after 2 idle hours, on restart, or when more than 50 visitors have uploads. Run a single server worker, because sessions aren't shared between processes.

## Deploy Free on Hugging Face Spaces

1. Create a new **Space** on Hugging Face and select **Docker** as the SDK.
2. Push this repository (excluding `.env` and any private/copyrighted PDFs).
3. Add `GROQ_API_KEY` under **Space Settings → Variables and secrets**.
4. Once built, paste your live Space URL into your GitHub repo's **About → Website** field and add a Live Demo badge at the top of this README.

## Run the Notebooks (Optional)

```bash
python -m pip install jupyter
python -m jupyter lab
```

Put a PDF in the `pdfs/` folder first. Each notebook uses the first PDF it finds there and saves an index that the web app then loads by default.

- `huggingface-cromadb-with-groq-llm.ipynb` — ChromaDB RAG pipeline with an auto-indexing Gradio chat cell
- `huggingface-faiss-with-groq-llm.ipynb` — Companion FAISS RAG pipeline
