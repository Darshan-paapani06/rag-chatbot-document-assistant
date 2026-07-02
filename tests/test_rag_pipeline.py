from src.chunking import TextChunk
from src.embeddings import HashingEmbeddingModel
from src.llm_clients import LocalExtractiveLLM
from src.rag_pipeline import RAGPipeline
from src.vector_store import SimpleVectorStore


def build_test_pipeline():
    chunks = [
        TextChunk(
            id="chunk001",
            text="RAG retrieves relevant document chunks before generating an answer with citations.",
            source="rag.md",
            metadata={},
        ),
        TextChunk(
            id="chunk002",
            text="A vector database stores document embeddings for similarity search.",
            source="vector.md",
            metadata={},
        ),
    ]
    embedding_model = HashingEmbeddingModel(dimensions=64)
    embeddings = embedding_model.embed_documents([chunk.text for chunk in chunks])
    store = SimpleVectorStore()
    store.add(chunks, embeddings)
    return RAGPipeline(
        embedding_model=embedding_model,
        llm_client=LocalExtractiveLLM(),
        vector_store=store,
    )


def test_rag_pipeline_returns_answer_and_sources():
    pipeline = build_test_pipeline()
    response = pipeline.ask("Why does RAG use citations?")
    assert "citation" in response.answer.lower() or "citations" in response.answer.lower()
    assert response.sources
    assert response.confidence >= 0


def test_empty_question_is_rejected():
    pipeline = build_test_pipeline()
    try:
        pipeline.ask("   ")
    except ValueError as exc:
        assert "Question" in str(exc)
    else:
        raise AssertionError("Expected ValueError for empty question")
