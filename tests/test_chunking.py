from src.chunking import split_text, chunk_documents
from src.document_loader import Document


def test_split_text_creates_chunks_with_overlap_guard():
    text = "Sentence one. " * 120
    chunks = split_text(text, chunk_size=120, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(chunk) <= 140 for chunk in chunks)


def test_chunk_documents_preserves_source_metadata():
    document = Document(text="RAG retrieves context before answering.", source="notes.md", metadata={"path": "notes.md"})
    chunks = chunk_documents([document], chunk_size=100, chunk_overlap=10)
    assert len(chunks) == 1
    assert chunks[0].source == "notes.md"
    assert chunks[0].metadata["path"] == "notes.md"
