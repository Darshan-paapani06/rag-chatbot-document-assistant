"""FastAPI application for the RAG chatbot."""

from __future__ import annotations

from pathlib import Path
from typing import List

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import DOCUMENTS_DIR, ensure_project_directories
from src.rag_pipeline import RAGPipeline


app = FastAPI(
    title="AI Chatbot with RAG",
    description="Document-grounded question answering API using embeddings and retrieval augmented generation.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = RAGPipeline()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Question to answer from indexed documents")
    top_k: int = Field(4, ge=1, le=10, description="Number of document chunks to retrieve")


@app.get("/")
def root() -> dict:
    return {
        "message": "AI Chatbot with RAG API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "rag-chatbot"}


@app.post("/ingest")
def ingest() -> dict:
    ensure_project_directories()
    return pipeline.ingest_directory(DOCUMENTS_DIR)


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    response = pipeline.ask(request.question, top_k=request.top_k)
    return {
        "question": response.question,
        "answer": response.answer,
        "confidence": response.confidence,
        "sources": response.sources,
    }


@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)) -> dict:
    ensure_project_directories()
    saved_files = []
    for upload in files:
        destination = DOCUMENTS_DIR / upload.filename
        destination.write_bytes(await upload.read())
        saved_files.append(str(destination))
    result = pipeline.ingest_directory(DOCUMENTS_DIR)
    return {"saved_files": saved_files, "ingestion": result}
