"""CLI entry point for document ingestion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import DOCUMENTS_DIR, ensure_project_directories
from src.rag_pipeline import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG vector store")
    parser.add_argument("--documents-dir", default=str(DOCUMENTS_DIR), help="Directory with PDF/TXT/MD/DOCX documents")
    args = parser.parse_args()

    ensure_project_directories()
    pipeline = RAGPipeline()
    result = pipeline.ingest_directory(Path(args.documents_dir))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
