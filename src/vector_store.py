"""Vector store implementations for retrieval."""

from __future__ import annotations

import json
import math
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import List, Sequence

from src.chunking import TextChunk


def cosine_similarity(vector_a: Sequence[float], vector_b: Sequence[float]) -> float:
    if len(vector_a) != len(vector_b):
        raise ValueError("Vectors must have the same dimension")
    dot = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(a * a for a in vector_a)) or 1.0
    norm_b = math.sqrt(sum(b * b for b in vector_b)) or 1.0
    return dot / (norm_a * norm_b)


class SimpleVectorStore:
    """Small, portable vector store using pickle + cosine similarity."""

    def __init__(self) -> None:
        self.chunks: list[TextChunk] = []
        self.embeddings: list[list[float]] = []

    def add(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks and embeddings must match")
        self.chunks.extend(chunks)
        self.embeddings.extend(embeddings)

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[dict]:
        scored = []
        for chunk, embedding in zip(self.chunks, self.embeddings):
            score = cosine_similarity(query_embedding, embedding)
            scored.append({"chunk": chunk, "score": score})
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def save(self, path: str | Path) -> None:
        store_path = Path(path)
        store_path.parent.mkdir(parents=True, exist_ok=True)
        with store_path.open("wb") as file:
            pickle.dump({"chunks": self.chunks, "embeddings": self.embeddings}, file)

    @classmethod
    def load(cls, path: str | Path) -> "SimpleVectorStore":
        store_path = Path(path)
        with store_path.open("rb") as file:
            payload = pickle.load(file)
        instance = cls()
        instance.chunks = payload["chunks"]
        instance.embeddings = payload["embeddings"]
        return instance

    def export_metadata(self, path: str | Path) -> None:
        metadata = [asdict(chunk) for chunk in self.chunks]
        Path(path).write_text(json.dumps(metadata, indent=2), encoding="utf-8")


class FAISSVectorStore:
    """FAISS-backed vector store for larger document collections."""

    def __init__(self) -> None:
        try:
            import faiss
        except Exception as exc:  # pragma: no cover - optional dependency guard
            raise ImportError("Install faiss-cpu to use FAISS: pip install faiss-cpu") from exc
        self.faiss = faiss
        self.index = None
        self.chunks: list[TextChunk] = []

    def add(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> None:
        try:
            import numpy as np
        except Exception as exc:  # pragma: no cover
            raise ImportError("Install numpy to use FAISS vector store") from exc

        matrix = np.array(embeddings).astype("float32")
        if self.index is None:
            self.index = self.faiss.IndexFlatIP(matrix.shape[1])
        self.index.add(matrix)
        self.chunks.extend(chunks)

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[dict]:
        try:
            import numpy as np
        except Exception as exc:  # pragma: no cover
            raise ImportError("Install numpy to use FAISS vector store") from exc
        if self.index is None:
            return []
        query = np.array([query_embedding]).astype("float32")
        scores, indices = self.index.search(query, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append({"chunk": self.chunks[int(idx)], "score": float(score)})
        return results
