# Local RAG Knowledge Base

A local, privacy-first Retrieval-Augmented Generation (RAG) system for chatting with your own PDF documents using AI. Powered by LangChain, FAISS, Ollama, and Streamlit.

## Features
- **PDF Ingestion:** Load and split PDFs, generate embeddings, and store them in a FAISS vector database.
- **Chat Q&A:** Ask questions about your documents using a local LLM (Llama 3.2 or Gemma).
- **Multi-PDF Support:** Upload, manage, and remove multiple PDFs via a web interface.
- **Source Tracking:** See which document(s) were used to answer each query.
- **Runs Locally:** No cloud dependencies; all data and models run on your machine.

## Quick Start

### 1. Install Requirements
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Ingest a PDF
Place your PDF (e.g., `sample.pdf`) in the project folder and run:
```bash
python ingest.py
```

### 3. Query via CLI
```bash
python query.py
```

### 4. Run the Web App
```bash
streamlit run app.py
```

Upload PDFs, chat, and manage your knowledge base from the browser.

## Project Structure
- `app.py` — Streamlit web app for chat and document management
- `ingest.py` — Script to ingest and index a PDF
- `query.py` — Command-line chat interface
- `requirements.txt` — Python dependencies
- `faiss_index_local/` — Local vector database (auto-generated)

## Requirements
- Python 3.8+
- Ollama (for local LLM and embeddings)
- Streamlit
- FAISS
- LangChain

## Remote Repository
This project is tracked at: [github.com/smaxiso/local-rag](https://github.com/smaxiso/local-rag)

## License
MIT
