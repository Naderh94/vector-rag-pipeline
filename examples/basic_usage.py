"""Example: Basic RAG pipeline usage."""

from src.config import PipelineConfig
from src.pipeline import RAGPipeline

# Initialize pipeline with defaults
config = PipelineConfig()
pipeline = RAGPipeline(config)

# Ingest some sample documents
docs = [
    {
        "text": "Python is a high-level, interpreted programming language. "
                "It supports multiple programming paradigms including structured, "
                "object-oriented, and functional programming.",
        "source": "python_overview.txt",
    },
    {
        "text": "Machine learning is a subset of artificial intelligence that focuses "
                "on building systems that learn from data. Common approaches include "
                "supervised learning, unsupervised learning, and reinforcement learning.",
        "source": "ml_intro.txt",
    },
    {
        "text": "Docker is a platform for developing, shipping, and running applications "
                "in containers. Containers package applications with their dependencies "
                "for consistent execution across environments.",
        "source": "docker_guide.txt",
    },
]

for doc in docs:
    count = pipeline.ingest(doc["text"], {"source": doc["source"]})
    print(f"Ingested {count} chunks from {doc['source']}")

# Query the pipeline
print("\n--- Query: What is machine learning? ---")
result = pipeline.query("What is machine learning?", use_llm=False)
print(f"Answer: {result['answer']}")
print(f"\nSources: {len(result['sources'])} documents retrieved")
