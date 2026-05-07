"""Document chunking strategies."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Chunk:
    """A single text chunk with metadata."""
    text: str
    metadata: dict = field(default_factory=dict)
    chunk_id: str = ""

    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = hashlib.sha256(self.text.encode()).hexdigest()[:16]


class TextChunker:
    """Split documents into overlapping chunks for embedding."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50, separator: str = "\n\n"):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator

    def chunk_text(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        """Split text into overlapping chunks."""
        if not text.strip():
            return []

        # Split by separator first (e.g., paragraphs).
        parts = text.split(self.separator)

        chunks: List[Chunk] = []
        current = ""

        for part in parts:
            if len(current) + len(part) <= self.chunk_size:
                current += (self.separator if current else "") + part
            else:
                if current:
                    chunks.append(Chunk(
                        text=current,
                        metadata=dict(metadata or {}),
                    ))
                # Handle oversized single parts by character splitting.
                if len(part) > self.chunk_size:
                    sub_chunks = self._split_by_chars(part)
                    chunks.extend(Chunk(text=sc, metadata=dict(metadata or {})) for sc in sub_chunks)
                    current = ""
                else:
                    current = part

        if current:
            chunks.append(Chunk(text=current, metadata=dict(metadata or {})))

        return chunks

    def _split_by_chars(self, text: str) -> List[str]:
        """Split oversized text by character count with overlap."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start = end - self.chunk_overlap
        return chunks


class RecursiveChunker(TextChunker):
    """Chunk by trying multiple separators in order of preference."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        super().__init__(chunk_size, chunk_overlap)
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def chunk_text(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        """Split text using recursive separator strategy."""
        return self._recursive_split(text, 0, metadata)

    def _recursive_split(self, text: str, sep_idx: int, metadata: Optional[dict]) -> List[Chunk]:
        if len(text) <= self.chunk_size:
            return [Chunk(text=text, metadata=dict(metadata or {}))]

        if sep_idx >= len(self.separators):
            return [Chunk(text=sc, metadata=dict(metadata or {}))
                    for sc in self._split_by_chars(text)]

        sep = self.separators[sep_idx]
        splits = text.split(sep)

        chunks: List[Chunk] = []
        current = ""

        for split in splits:
            if current and len(current) + len(sep) + len(split) > self.chunk_size:
                chunks.append(Chunk(text=current, metadata=dict(metadata or {})))
                current = split
            else:
                current += (sep if current else "") + split

        if current:
            chunks.append(Chunk(text=current, metadata=dict(metadata or {})))

        # If any chunk is still too large, recurse with next separator.
        final_chunks = []
        for c in chunks:
            if len(c.text) > self.chunk_size:
                final_chunks.extend(
                    self._recursive_split(c.text, sep_idx + 1, metadata)
                )
            else:
                final_chunks.append(c)

        return final_chunks
