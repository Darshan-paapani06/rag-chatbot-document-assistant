"""Project configuration utilities for the RAG chatbot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"
ASSETS_DIR = BASE_DIR / "assets"


@dataclass(frozen=True)
class RAGConfig:
    """Runtime configuration for retrieval and generation."""

    chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("RAG_TOP_K", "4"))
    min_similarity: float = float(os.getenv("RAG_MIN_SIMILARITY", "0.05"))
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local_hashing")
    llm_provider: str = os.getenv("LLM_PROVIDER", "local")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    openai_embedding_model: str = os.getenv(
        "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
    )
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
    vector_backend: str = os.getenv("VECTOR_BACKEND", "simple")


DEFAULT_CONFIG = RAGConfig()


def ensure_project_directories() -> None:
    """Create runtime directories used by the app."""

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
