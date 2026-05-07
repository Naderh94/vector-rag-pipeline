"""Tests for chunking strategies."""

from src.chunker import TextChunker, RecursiveChunker, Chunk


def test_text_chunker_basic():
    chunker = TextChunker(chunk_size=50, chunk_overlap=10, separator="\n\n")
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph here."
    chunks = chunker.chunk_text(text, {"source": "test"})

    assert len(chunks) >= 2
    assert all(isinstance(c, Chunk) for c in chunks)
    assert all(c.metadata.get("source") == "test" for c in chunks)


def test_text_chunker_empty():
    chunker = TextChunker(chunk_size=50, chunk_overlap=10)
    assert chunker.chunk_text("") == []
    assert chunker.chunk_text("   ") == []


def test_text_chunker_oversized():
    chunker = TextChunker(chunk_size=20, chunk_overlap=5, separator="\n\n")
    text = "A" * 50
    chunks = chunker.chunk_text(text)

    assert len(chunks) > 1
    assert all(len(c.text) <= 20 for c in chunks)


def test_recursive_chunker():
    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
    text = """Introduction to the topic.

This is a longer paragraph that discusses the main ideas in detail.
It spans multiple sentences.

Conclusion of the discussion."""

    chunks = chunker.chunk_text(text, {"source": "doc"})
    assert len(chunks) >= 1
    assert all(isinstance(c, Chunk) for c in chunks)


def test_chunk_id_generation():
    chunker = TextChunker(chunk_size=100, chunk_overlap=10)
    chunks = chunker.chunk_text("hello world")

    assert len(chunks) == 1
    assert chunks[0].chunk_id != ""
    assert len(chunks[0].chunk_id) == 16
