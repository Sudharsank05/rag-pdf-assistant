# PDF Retriever RAG

A Python notebook that builds a retrieval-augmented generation (RAG) pipeline over a PDF using Hugging Face embeddings, ChromaDB, LangChain, and Groq.

## Features

- Loads PDF content with `PyPDFLoader`
- Splits documents into overlapping chunks
- Generates embeddings with `sentence-transformers/all-MiniLM-L6-v2`
- Stores and retrieves vectors with persistent ChromaDB storage
- Generates grounded answers through a Groq-hosted chat model

## Project Structure

```text
.
├── huggingface-cromadb-with-groq-llm.ipynb
├── pdfs/
│   └── Design of Everyday Things Book.pdf
├── chroma_db/
├── requirements.txt
└── README.md
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
HUGGINGFACE_API_KEY=your_huggingface_api_key
```

The Hugging Face key is optional for the public embedding model currently used in the notebook.

## Run the Notebook

Open `huggingface-cromadb-with-groq-llm.ipynb` in Jupyter Lab or VS Code and run the cells in order.
The final cells install Gradio and launch an interactive chat UI for the existing RAG chain.

You can install Jupyter separately if it is not already available:

```bash
python -m pip install jupyter
python -m jupyter lab
```

## How It Works

1. The PDF is loaded and split into chunks.
2. Hugging Face creates a vector embedding for each chunk.
3. ChromaDB stores the embeddings persistently in `chroma_db/`.
4. A user query retrieves the most relevant chunks.
5. LangChain passes the retrieved context and question to the Groq chat model.
6. The model produces an answer restricted to the retrieved context.

## Notes

- Keep API keys in `.env`; do not commit the file to source control.
- The notebook creates or updates `chroma_db/` when it persists the vector index.
- Replace the PDF path or add new PDFs if you want to build a vector index for different documents.
