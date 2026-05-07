"""Configuration for the RAG pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class EmbeddingConfig(BaseModel):
    """Embedding model configuration."""
    provider: str = "openai"
    model: str = "text-embedding-3-small"
    dimensions: int = 1536


class LLMConfig(BaseModel):
    """LLM configuration for response generation."""
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.1
    max_tokens: int = 1024


class ChunkingConfig(BaseModel):
    """Text chunking configuration."""
    chunk_size: int = 500
    chunk_overlap: int = 50
    separator: str = "\n\n"


class VectorStoreConfig(BaseModel):
    """Vector database configuration."""
    provider: str = "chroma"
    persist_directory: str = "./data/chroma_db"
    collection_name: str = "documents"
    host: Optional[str] = None
    port: Optional[int] = None


class PipelineConfig(BaseModel):
    """Complete RAG pipeline configuration."""
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    top_k: int = 4
    system_prompt: str = (
        "You are a helpful assistant. Use the provided context to answer the question. "
        "If the context doesn't contain relevant information, say so clearly."
    )

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """Load configuration from environment variables."""
        return cls(
            embedding=EmbeddingConfig(
                model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
                dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "1536")),
            ),
            llm=LLMConfig(
                model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
                temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
            ),
            chunking=ChunkingConfig(
                chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
                chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
            ),
            vector_store=VectorStoreConfig(
                persist_directory=os.getenv("CHROMA_DIR", "./data/chroma_db"),
                collection_name=os.getenv("COLLECTION_NAME", "documents"),
                host=os.getenv("CHROMA_HOST"),
                port=int(os.getenv("CHROMA_PORT", "0")) if os.getenv("CHROMA_PORT") else None,
            ),
            top_k=int(os.getenv("TOP_K", "4")),
        )
