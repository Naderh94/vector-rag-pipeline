"""Document retriever: combines embedding and vector store for search."""

from __future__ import annotations

from typing import List, Tuple

from .chunker import Chunk
from .config import PipelineConfig
from .embedding_store import EmbeddingService


class Retriever:
    """Retrieve relevant document chunks for a given query."""

    def __init__(self, store: EmbeddingService, config: PipelineConfig):
        self.store = store
        self.config = config

    def retrieve(self, query: str, query_embedding: List[float]) -> List[Tuple[str, str, dict]]:
        """Retrieve top-k relevant chunks for the query."""
        return self.store.query(query_embedding, top_k=self.config.top_k)

    def retrieve_and_format(self, query: str, query_embedding: List[float]) -> str:
        """Retrieve chunks and format them as context for the LLM."""
        results = self.retrieve(query, query_embedding)
        if not results:
            return "No relevant context found."

        context_parts = []
        for i, (text, chunk_id, meta) in enumerate(results, 1):
            source = meta.get("source", "unknown")
            context_parts.append(f"[{i}] Source: {source}\n{text}")

        return "\n\n---\n\n".join(context_parts)
