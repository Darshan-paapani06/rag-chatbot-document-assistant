"""Embedding providers used by the RAG pipeline."""

from __future__ import annotations

import hashlib
import math
import os
import re
from abc import ABC, abstractmethod
from typing import Iterable, List

from src.config import DEFAULT_CONFIG


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")


class BaseEmbeddingModel(ABC):
    """Embedding interface used by vector stores."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError


class HashingEmbeddingModel(BaseEmbeddingModel):
    """Deterministic local embedding model for offline demos and tests.

    It creates normalized bag-of-token hashing vectors. It is not as semantically
    strong as OpenAI/SentenceTransformer embeddings, but it makes the portfolio
    project runnable without paid API keys.
    """

    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = TOKEN_PATTERN.findall(text.lower())
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            index = int(digest, 16) % self.dimensions
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class OpenAIEmbeddingModel(BaseEmbeddingModel):
    """OpenAI embeddings provider.

    Requires OPENAI_API_KEY in the environment.
    """

    def __init__(self, model: str = DEFAULT_CONFIG.openai_embedding_model):
        if not os.getenv("OPENAI_API_KEY"):
            raise EnvironmentError("OPENAI_API_KEY is required for OpenAI embeddings")
        try:
            from openai import OpenAI
        except Exception as exc:  # pragma: no cover - optional dependency guard
            raise ImportError("Install openai to use OpenAI embeddings: pip install openai") from exc
        self.client = OpenAI()
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def get_embedding_model(provider: str | None = None) -> BaseEmbeddingModel:
    """Factory for embedding providers."""

    selected_provider = (provider or DEFAULT_CONFIG.embedding_provider).lower()
    if selected_provider in {"openai", "openai_embeddings"}:
        return OpenAIEmbeddingModel()
    if selected_provider in {"local", "local_hashing", "hashing"}:
        return HashingEmbeddingModel()
    raise ValueError(f"Unsupported embedding provider: {selected_provider}")
