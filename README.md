# Vector RAG Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A production-grade Retrieval-Augmented Generation (RAG) pipeline with modular components for document ingestion, intelligent chunking, embedding, vector retrieval, and LLM-powered response generation.

## Overview

Vector RAG Pipeline provides a complete, extensible framework for building RAG applications. It handles the full lifecycle: document parsing → chunking → embedding → storage → retrieval → generation.

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Document    │────>│   Chunker    │────>│   Embedder   │
│  Ingestion   │     │ (recursive)  │     │ (OpenAI)     │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │
┌──────────────┐     ┌──────────────┐             │
│   LLM Gen    │<────│  Retriever   │<────────────┘
│  (GPT-4o)    │     │ (top-k)      │
└──────────────┘     └──────┬───────┘
                             │
                      ┌──────┴───────┐
                      │  Vector DB   │
                      │  (ChromaDB)  │
                      └──────────────┘
```

## Features

| Component | Description |
|-----------|-------------|
| **Chunker** | Recursive text splitting with multiple separator strategies |
| **Embedding** | OpenAI embeddings with configurable dimensions |
| **Vector Store** | ChromaDB persistence (local or server mode) |
| **Retriever** | Cosine-similarity top-k retrieval with formatted context |
| **Generator** | LLM response generation with system prompt control |
| **API** | FastAPI REST endpoints for all operations |
| **CLI** | Command-line interface for ingestion and querying |

## Quick Start

### Installation

```bash
git clone https://github.com/Naderh94/vector-rag-pipeline.git
cd vector-rag-pipeline
pip install -e ".[dev]"
```

### Configuration

```bash
cp .env.example .env
# Edit .env with your OpenAI API key
```

### Using the CLI

```bash
# Ingest a text file
rag-cli ingest --file docs/readme.md --source "documentation"

# Ingest a directory
rag-cli ingest --dir ./knowledge-base/

# Query
rag-cli query "What is the deployment process?"

# Query without LLM (offline mode)
rag-cli query "What services are available?" --no-llm

# View stats
rag-cli stats
```

### Using the Python API

```python
from src.pipeline import RAGPipeline

pipeline = RAGPipeline()

# Ingest
pipeline.ingest("Your document text here...", {"source": "my-doc"})

# Query
result = pipeline.query("What does this document say about X?")
print(result["answer"])
```

### Running the API Server

```bash
# Direct
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

# Docker
docker build -t vector-rag-pipeline .
docker run -p 8000:8000 -e OPENAI_API_KEY=your-key vector-rag-pipeline
```

## API Documentation

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/query` | Query the RAG pipeline |
| `POST` | `/ingest` | Ingest raw text |
| `POST` | `/ingest/file` | Ingest a file |
| `POST` | `/ingest/directory` | Ingest a directory of files |
| `GET` | `/stats` | Pipeline statistics |

### Query Request

```json
{
  "question": "How do I configure rate limiting?",
  "use_llm": true
}
```

### Query Response

```json
{
  "question": "How do I configure rate limiting?",
  "answer": "Rate limiting is configured in the config.yaml file...",
  "context_used": "[1] Source: docs/config.md\nTo configure rate limiting...",
  "sources": [
    {"text": "...", "id": "abc123", "metadata": {"source": "docs/config.md"}}
  ]
}
```

## Project Structure

```
.
├── src/
│   ├── __init__.py
│   ├── api.py              # FastAPI REST API
│   ├── chunker.py          # Document chunking strategies
│   ├── cli.py              # Command-line interface
│   ├── config.py           # Pydantic configuration models
│   ├── embedding_store.py  # ChromaDB vector store operations
│   ├── generator.py        # LLM response generation
│   ├── pipeline.py         # Main RAG pipeline orchestrator
│   └── retriever.py        # Context retrieval logic
├── tests/
│   └── test_chunker.py
├── examples/
│   └── basic_usage.py
├── pyproject.toml
├── Makefile
├── Dockerfile
├── .env.example
└── README.md
```

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Run `make lint` and `make test` to verify
4. Open a Pull Request

## License

MIT License — see [LICENSE](LICENSE) for details.
