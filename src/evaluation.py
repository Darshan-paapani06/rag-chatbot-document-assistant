"""Simple evaluation utilities for RAG quality checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from src.rag_pipeline import RAGPipeline


@dataclass
class EvaluationItem:
    question: str
    expected_keywords: list[str]


DEFAULT_EVAL_SET = [
    EvaluationItem(
        question="What is retrieval augmented generation?",
        expected_keywords=["retrieval", "generation", "documents"],
    ),
    EvaluationItem(
        question="Why should answers include citations?",
        expected_keywords=["source", "trust", "grounded"],
    ),
]


def keyword_hit_rate(answer: str, keywords: list[str]) -> float:
    answer_lower = answer.lower()
    if not keywords:
        return 0.0
    hits = sum(1 for keyword in keywords if keyword.lower() in answer_lower)
    return hits / len(keywords)


def evaluate_pipeline(pipeline: RAGPipeline, eval_set: Iterable[EvaluationItem] = DEFAULT_EVAL_SET) -> list[dict]:
    results = []
    for item in eval_set:
        response = pipeline.ask(item.question)
        results.append(
            {
                "question": item.question,
                "confidence": response.confidence,
                "keyword_hit_rate": keyword_hit_rate(response.answer, item.expected_keywords),
                "answer": response.answer,
            }
        )
    return results
