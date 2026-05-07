"""RAG Pipeline: orchestrates ingestion, chunking, embedding, retrieval, and generation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from .chunker import Chunk, RecursiveChunker
from .config import PipelineConfig
from .embedding_store import EmbeddingService
from .generator import ResponseGenerator
from .retriever import Retriever


class RAGPipeline:
    """End-to-end RAG pipeline."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig.from_env()
        self.chunker = RecursiveChunker(
            chunk_size=self.config.chunking.chunk_size,
            chunk_overlap=self.config.chunking.chunk_overlap,
        )
        self.store = EmbeddingService(self.config.vector_store)
        self.retriever = Retriever(self.store, self.config)
        self.generator = ResponseGenerator(
            system_prompt=self.config.system_prompt,
            model=self.config.llm.model,
            temperature=self.config.llm.temperature,
        )

    def ingest(self, text: str, metadata: Optional[dict] = None) -> int:
        """Ingest text: chunk, embed, and store."""
        chunks = self.chunker.chunk_text(text, metadata)
        if not chunks:
            return 0

        embeddings = self._embed([c.text for c in chunks])
        return self.store.upsert(chunks, embeddings)

    def ingest_file(self, filepath: str, metadata: Optional[dict] = None) -> int:
        """Ingest a text or markdown file."""
        path = Path(filepath)
        text = path.read_text(encoding="utf-8")
        meta = metadata or {}
        meta["source"] = str(path)
        return self.ingest(text, meta)

    def ingest_directory(self, dirpath: str, extensions: Optional[List[str]] = None) -> int:
        """Ingest all matching files in a directory."""
        exts = set(extensions or [".txt", ".md"])
        total = 0
        for path in Path(dirpath).rglob("*"):
            if path.suffix.lower() in exts and path.is_file():
                total += self.ingest_file(str(path), {"source": str(path)})
        return total

    def query(self, question: str, use_llm: bool = True) -> dict:
        """Query the RAG pipeline and get an answer."""
        query_embedding = self._embed([question])[0]
        context = self.retriever.retrieve_and_format(question, query_embedding)

        if use_llm and os.getenv("OPENAI_API_KEY"):
            answer = self.generator.generate(question, context)
        else:
            answer = self.generator.generate_no_llm(question, context)

        sources = self.retriever.retrieve(question, query_embedding)

        return {
            "question": question,
            "answer": answer,
            "context_used": context,
            "sources": [{"text": t, "id": c, "metadata": m} for t, c, m in sources],
        }

    def _embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using the configured provider."""
        if self.config.embedding.provider == "openai":
            return self._openai_embed(texts)
        else:
            raise ValueError(f"Unsupported embedding provider: {self.config.embedding.provider}")

    def _openai_embed(self, texts: List[str]) -> List[List[float]]:
        from openai import OpenAI
        client = OpenAI()
        response = client.embeddings.create(
            model=self.config.embedding.model,
            input=texts,
        )
        return [d.embedding for d in response.data]

    def stats(self) -> dict:
        """Return pipeline statistics."""
        return {
            "total_documents": self.store.count(),
            "chunk_size": self.config.chunking.chunk_size,
            "chunk_overlap": self.config.chunking.chunk_overlap,
            "embedding_model": self.config.embedding.model,
            "llm_model": self.config.llm.model,
        }
