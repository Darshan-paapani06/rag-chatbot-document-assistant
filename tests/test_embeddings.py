from src.embeddings import HashingEmbeddingModel
from src.vector_store import cosine_similarity


def test_hashing_embedding_is_deterministic():
    model = HashingEmbeddingModel(dimensions=64)
    first = model.embed_query("retrieval augmented generation")
    second = model.embed_query("retrieval augmented generation")
    assert first == second


def test_related_texts_have_positive_similarity():
    model = HashingEmbeddingModel(dimensions=64)
    query = model.embed_query("document retrieval citations")
    doc = model.embed_query("retrieval from documents should include citations")
    assert cosine_similarity(query, doc) > 0
