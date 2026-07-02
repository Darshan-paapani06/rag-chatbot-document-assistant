from src.evaluation import keyword_hit_rate


def test_keyword_hit_rate():
    score = keyword_hit_rate("RAG uses retrieval and generation", ["retrieval", "generation", "citations"])
    assert round(score, 2) == 0.67
