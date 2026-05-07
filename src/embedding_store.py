"""Vector store operations with ChromaDB."""

from __future__ import annotations

from typing import List, Optional, Tuple

import chromadb
from chromadb.config import Settings

from .config import VectorStoreConfig
from .chunker import Chunk


class EmbeddingService:
    """Manage embeddings via ChromaDB (supports local and remote)."""

    def __init__(self, config: VectorStoreConfig):
        self.config = config

        if config.host:
            self.client = chromadb.HttpClient(host=config.host, port=config.port or 8000)
        else:
            self.client = chromadb.PersistentClient(
                path=config.persist_directory,
                settings=Settings(anonymized_telemetry=False),
            )

        self.collection = self.client.get_or_create_collection(
            name=config.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, chunks: List[Chunk], embeddings: List[List[float]]) -> int:
        """Insert or update chunks with their embeddings."""
        ids = [c.chunk_id for c in chunks]
        texts = [c.text for c in chunks]
        metadatas = [c.metadata for c in chunks]

        batch_size = 500
        added = 0
        for i in range(0, len(ids), batch_size):
            end = i + batch_size
            self.collection.upsert(
                ids=ids[i:end],
                documents=texts[i:end],
                embeddings=embeddings[i:end],
                metadatas=metadatas[i:end],
            )
            added += len(ids[i:end])

        return added

    def query(self, query_embedding: List[float], top_k: int = 4) -> List[Tuple[str, str, dict]]:
        """Query the vector store, returning (text, chunk_id, metadata)."""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        if not results["ids"] or not results["ids"][0]:
            return []

        return [
            (doc, cid, meta)
            for doc, cid, meta in zip(
                results["documents"][0],
                results["ids"][0],
                results["metadatas"][0] or [{}] * len(results["ids"][0]),
            )
        ]

    def delete(self, chunk_ids: List[str]) -> int:
        """Delete chunks by ID."""
        self.collection.delete(ids=chunk_ids)
        return len(chunk_ids)

    def count(self) -> int:
        """Return total number of stored documents."""
        return self.collection.count()

    def reset_collection(self) -> None:
        """Delete and recreate the collection."""
        self.client.delete_collection(self.config.collection_name)
        self.collection = self.client.create_collection(
            name=self.config.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
