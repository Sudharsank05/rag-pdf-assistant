# PDF Retriever RAG

An end-to-end Retrieval-Augmented Generation (RAG) application that answers questions from PDF documents using Hugging Face embeddings, ChromaDB, LangChain, Groq, and a Gradio chat interface.

> The current notebook includes both the complete RAG pipeline and an interactive Gradio UI. Responses are grounded in retrieved PDF content rather than generated only from the language model's training data.

## Why This Project

Large language models cannot reliably answer questions about private or domain-specific documents without an external retrieval mechanism. This project demonstrates how to:

- Load and process PDF data
- Convert document text into semantic embeddings
- Persist and search vectors efficiently
- Retrieve the most relevant context for a question
- Generate a grounded response with an LLM
- Expose the workflow through an interactive chat interface

## Features

- PDF document ingestion with `PyPDFLoader`
- Recursive text chunking with configurable chunk size and overlap
- Semantic embeddings using `sentence-transformers/all-MiniLM-L6-v2`
- Persistent vector storage and similarity search with ChromaDB
- Modular LangChain RAG pipeline
- Context-grounded answer generation with Groq's chat model
- Interactive Gradio chat UI
- Example prompts for immediate testing

## Tech Stack

| Area | Technology |
|---|---|
| Language | Python |
| PDF Loading | LangChain PyPDFLoader |
| Text Splitting | LangChain RecursiveCharacterTextSplitter |
| Embeddings | Hugging Face Sentence Transformers |
| Vector Database | ChromaDB |
| LLM | Groq via LangChain |
| RAG Framework | LangChain |
| UI | Gradio |
| Environment | Jupyter Notebook, python-dotenv |

## RAG Architecture

```text
PDF
  │
  ▼
PyPDFLoader
  │
  ▼
Text Chunking
  │
  ▼
Hugging Face Embeddings
  │
  ▼
ChromaDB Vector Store
  │
  ├── Similarity Search
  │
  ▼
Retrieved Context + User Question
  │
  ▼
LangChain Prompt
  │
  ▼
Groq Chat Model
  │
  ▼
Grounded Answer in Gradio
```

## Project Structure

```text
.
├── huggingface-cromadb-with-groq-llm.ipynb
├── pdfs/
│   └── Design of Everyday Things Book.pdf
├── chroma_db/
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

### 4. Configure API Keys

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
HUGGINGFACE_API_KEY=your_huggingface_api_key
```

The Hugging Face key is optional for the public embedding model used in this notebook.

Never commit API keys or `.env` files to GitHub.

## Run the Project

Start Jupyter:

```bash
python -m jupyter lab
```

Open `huggingface-cromadb-with-groq-llm.ipynb` and run the cells in order:

1. Install and import LangChain, ChromaDB, and Hugging Face dependencies.
2. Load the PDF from `pdfs/`.
3. Split the document into overlapping chunks.
4. Generate embeddings and create the ChromaDB vector store.
5. Build the LangChain RAG chain with the Groq model.
6. Run the final Gradio cells to launch the chat interface.

The Gradio chat UI supports example questions and allows custom PDF-related queries.

## Example Questions

- What is UI?
- What is Human Error?
- Who is the author of this book?

## Persistence and Customization

The notebook stores the vector index in `chroma_db/`. This directory is ignored by Git because it is generated locally and can be recreated by rerunning the indexing cells.

To use another PDF:

1. Add the PDF to `pdfs/`.
2. Update the `PyPDFLoader` file path.
3. Rerun the document loading and vector indexing cells.

## Environment and Security

- Python 3.10 or newer is recommended
- API keys are loaded from `.env`
- `.env`, virtual environments, caches, and generated vector databases are excluded through `.gitignore`

## Limitations

- Answer quality depends on PDF extraction quality and text chunking
- Scanned PDFs may require OCR before indexing
- The current example uses a fixed sample PDF and a persistent local ChromaDB index
- Groq and Hugging Face usage may require network access and valid account credentials
