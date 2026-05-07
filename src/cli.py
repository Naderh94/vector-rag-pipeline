"""CLI interface for the RAG pipeline."""

from __future__ import annotations

import argparse
import json
import sys

from .config import PipelineConfig
from .pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="Vector RAG Pipeline CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest text or files")
    ingest_parser.add_argument("--text", type=str, help="Raw text to ingest")
    ingest_parser.add_argument("--file", type=str, help="File path to ingest")
    ingest_parser.add_argument("--dir", type=str, help="Directory to ingest")
    ingest_parser.add_argument("--source", type=str, help="Source metadata")

    # Query command
    query_parser = subparsers.add_parser("query", help="Query the RAG pipeline")
    query_parser.add_argument("question", type=str, help="Question to ask")
    query_parser.add_argument("--no-llm", action="store_true", help="Skip LLM generation")

    # Stats command
    subparsers.add_parser("stats", help="Show pipeline statistics")

    # Reset command
    subparsers.add_parser("reset", help="Reset the vector store")

    args = parser.parse_args()
    config = PipelineConfig.from_env()
    pipeline = RAGPipeline(config)

    if args.command == "ingest":
        if args.text:
            meta = {"source": args.source} if args.source else None
            count = pipeline.ingest(args.text, meta)
            print(f"Ingested {count} chunks")
        elif args.file:
            meta = {"source": args.source} if args.source else None
            count = pipeline.ingest_file(args.file, meta)
            print(f"Ingested {count} chunks from {args.file}")
        elif args.dir:
            count = pipeline.ingest_directory(args.dir)
            print(f"Ingested {count} chunks from {args.dir}")
        else:
            print("Error: provide --text, --file, or --dir", file=sys.stderr)
            sys.exit(1)

    elif args.command == "query":
        result = pipeline.query(args.question, use_llm=not args.no_llm)
        print(json.dumps(result, indent=2))

    elif args.command == "stats":
        print(json.dumps(pipeline.stats(), indent=2))

    elif args.command == "reset":
        pipeline.store.reset_collection()
        print("Vector store reset successfully")


if __name__ == "__main__":
    main()
