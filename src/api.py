"""FastAPI REST API for the RAG pipeline."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .config import PipelineConfig
from .pipeline import RAGPipeline


class QueryRequest(BaseModel):
    question: str
    use_llm: bool = True


class IngestRequest(BaseModel):
    text: str
    source: Optional[str] = None
    metadata: Optional[dict] = None


class IngestDirectoryRequest(BaseModel):
    directory: str
    extensions: Optional[List[str]] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = RAGPipeline()
    yield


app = FastAPI(
    title="Vector RAG Pipeline API",
    description="Production RAG pipeline with document ingestion, retrieval, and response generation.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/query")
async def query(req: QueryRequest):
    """Query the RAG pipeline."""
    pipeline: RAGPipeline = app.state.pipeline
    try:
        result = pipeline.query(req.question, use_llm=req.use_llm)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
async def ingest(req: IngestRequest):
    """Ingest text into the vector store."""
    pipeline: RAGPipeline = app.state.pipeline
    try:
        metadata = req.metadata or {}
        if req.source:
            metadata["source"] = req.source
        count = pipeline.ingest(req.text, metadata)
        return {"ingested_chunks": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/file")
async def ingest_file(filepath: str, source: Optional[str] = None):
    """Ingest a file into the vector store."""
    pipeline: RAGPipeline = app.state.pipeline
    try:
        count = pipeline.ingest_file(filepath, {"source": source or filepath})
        return {"ingested_chunks": count}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="File not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/directory")
async def ingest_directory(req: IngestDirectoryRequest):
    """Ingest all matching files in a directory."""
    pipeline: RAGPipeline = app.state.pipeline
    try:
        count = pipeline.ingest_directory(req.directory, req.extensions)
        return {"ingested_chunks": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def stats():
    """Get pipeline statistics."""
    pipeline: RAGPipeline = app.state.pipeline
    return pipeline.stats()
