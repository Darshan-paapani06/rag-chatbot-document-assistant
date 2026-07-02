"""Text chunking utilities for RAG ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from src.document_loader import Document


@dataclass
class TextChunk:
    """A retrievable chunk with source metadata."""

    id: str
    text: str
    source: str
    metadata: dict


def clean_text(text: str) -> str:
    """Normalize whitespace without destroying document meaning."""

    lines = [line.strip() for line in text.splitlines()]
    compact_lines = [line for line in lines if line]
    return "\n".join(compact_lines)


def split_text(text: str, chunk_size: int = 900, chunk_overlap: int = 150) -> List[str]:
    """Split text into overlapping character chunks.

    Character chunking is intentionally simple, explainable, and dependency-light.
    It works well for portfolio demos and can be swapped with LangChain splitters later.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    normalized = clean_text(text)
    if len(normalized) <= chunk_size:
        return [normalized] if normalized else []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = start + chunk_size
        candidate = normalized[start:end]

        # Try to avoid cutting sentences in half when possible.
        if end < len(normalized):
            breakpoint = max(candidate.rfind(". "), candidate.rfind("\n"), candidate.rfind("? "))
            if breakpoint > chunk_size * 0.55:
                end = start + breakpoint + 1
                candidate = normalized[start:end]

        chunks.append(candidate.strip())
        next_start = end - chunk_overlap
        start = next_start if next_start > start else end
    return [chunk for chunk in chunks if chunk]


def chunk_documents(
    documents: list[Document], chunk_size: int = 900, chunk_overlap: int = 150
) -> list[TextChunk]:
    """Convert documents into source-aware text chunks."""

    output: list[TextChunk] = []
    for doc_index, document in enumerate(documents):
        pieces = split_text(document.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for chunk_index, text in enumerate(pieces):
            chunk_id = f"doc{doc_index:03d}_chunk{chunk_index:03d}"
            metadata = {**document.metadata, "chunk_index": chunk_index}
            output.append(
                TextChunk(id=chunk_id, text=text, source=document.source, metadata=metadata)
            )
    return output
