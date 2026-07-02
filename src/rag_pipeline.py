"""End-to-end RAG pipeline: retrieve relevant chunks and generate an answer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from src.config import DEFAULT_CONFIG, DOCUMENTS_DIR, VECTOR_STORE_DIR, RAGConfig
from src.document_loader import load_documents
from src.chunking import TextChunk, chunk_documents
from src.embeddings import BaseEmbeddingModel, get_embedding_model
from src.llm_clients import BaseLLMClient, get_llm_client
from src.vector_store import SimpleVectorStore


STORE_FILE = VECTOR_STORE_DIR / "simple_vector_store.pkl"


@dataclass
class RAGAnswer:
    question: str
    answer: str
    sources: list[dict]
    confidence: float


class RAGPipeline:
    """Production-style but lightweight RAG pipeline."""

    def __init__(
        self,
        config: RAGConfig = DEFAULT_CONFIG,
        embedding_model: BaseEmbeddingModel | None = None,
        llm_client: BaseLLMClient | None = None,
        vector_store: SimpleVectorStore | None = None,
    ) -> None:
        self.config = config
        self.embedding_model = embedding_model or get_embedding_model(config.embedding_provider)
        self.llm_client = llm_client or get_llm_client(config.llm_provider)
        self.vector_store = vector_store or SimpleVectorStore()

    def ingest_directory(self, directory: str | Path = DOCUMENTS_DIR) -> dict:
        documents = load_documents(directory)
        chunks = chunk_documents(
            documents,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        embeddings = self.embedding_model.embed_documents([chunk.text for chunk in chunks])
        self.vector_store = SimpleVectorStore()
        self.vector_store.add(chunks, embeddings)
        VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
        self.vector_store.save(STORE_FILE)
        return {
            "documents": len(documents),
            "chunks": len(chunks),
            "store_path": str(STORE_FILE),
        }

    def load_store(self, path: str | Path = STORE_FILE) -> None:
        self.vector_store = SimpleVectorStore.load(path)

    def ask(self, question: str, top_k: int | None = None) -> RAGAnswer:
        if not question.strip():
            raise ValueError("Question cannot be empty")
        if not self.vector_store.chunks:
            if STORE_FILE.exists():
                self.load_store(STORE_FILE)
            else:
                self.ingest_directory(DOCUMENTS_DIR)

        query_embedding = self.embedding_model.embed_query(question)
        retrieved = self.vector_store.search(query_embedding, top_k or self.config.top_k)
        filtered = [item for item in retrieved if item["score"] >= self.config.min_similarity]
        usable = filtered or retrieved[:1]

        context_blocks = []
        sources = []
        for item in usable:
            chunk: TextChunk = item["chunk"]
            citation = f"{chunk.source}: {chunk.id}"
            context_blocks.append(
                {"text": chunk.text, "citation": citation, "score": round(item["score"], 4)}
            )
            sources.append(
                {
                    "source": chunk.source,
                    "chunk_id": chunk.id,
                    "score": round(item["score"], 4),
                    "preview": chunk.text[:240],
                }
            )

        answer = self.llm_client.generate(question, context_blocks)
        confidence = round(max((item["score"] for item in usable), default=0.0), 4)
        return RAGAnswer(question=question, answer=answer, sources=sources, confidence=confidence)
