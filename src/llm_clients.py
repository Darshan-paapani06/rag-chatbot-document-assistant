"""LLM providers for grounded answer generation."""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from typing import Iterable

from src.config import DEFAULT_CONFIG


SYSTEM_PROMPT = """You are a helpful enterprise RAG assistant.
Answer only from the provided context.
If the answer is not in the context, say that the documents do not contain enough information.
Use concise, business-friendly language.
Cite sources using [source: chunk_id] when possible.
"""


class BaseLLMClient(ABC):
    @abstractmethod
    def generate(self, question: str, context_blocks: list[dict]) -> str:
        raise NotImplementedError


class LocalExtractiveLLM(BaseLLMClient):
    """Offline fallback answer generator for demos and tests."""

    def generate(self, question: str, context_blocks: list[dict]) -> str:
        if not context_blocks:
            return "The indexed documents do not contain enough information to answer this question."

        question_terms = set(re.findall(r"[a-zA-Z0-9_]+", question.lower()))
        candidates: list[tuple[int, str, str]] = []
        for block in context_blocks:
            text = block["text"]
            sentences = re.split(r"(?<=[.!?])\s+", text)
            for sentence in sentences:
                sentence_terms = set(re.findall(r"[a-zA-Z0-9_]+", sentence.lower()))
                overlap = len(question_terms.intersection(sentence_terms))
                if overlap > 0:
                    candidates.append((overlap, sentence.strip(), block["citation"]))

        if not candidates:
            best = context_blocks[0]
            excerpt = best["text"][:450].strip()
            return f"Based on the closest document section: {excerpt} [{best['citation']}]"

        candidates.sort(key=lambda item: item[0], reverse=True)
        selected = candidates[:3]
        answer_lines = [f"- {sentence} [{citation}]" for _, sentence, citation in selected]
        return "Here is the most relevant answer from the indexed documents:\n" + "\n".join(
            answer_lines
        )


class OpenAILLMClient(BaseLLMClient):
    """OpenAI LLM provider using the official Python SDK."""

    def __init__(self, model: str = DEFAULT_CONFIG.openai_model):
        if not os.getenv("OPENAI_API_KEY"):
            raise EnvironmentError("OPENAI_API_KEY is required for OpenAI generation")
        try:
            from openai import OpenAI
        except Exception as exc:  # pragma: no cover
            raise ImportError("Install openai to use OpenAI provider: pip install openai") from exc
        self.client = OpenAI()
        self.model = model

    def generate(self, question: str, context_blocks: list[dict]) -> str:
        context = "\n\n".join(
            f"Source: {block['citation']}\n{block['text']}" for block in context_blocks
        )
        user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        response = self.client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.output_text


class AnthropicLLMClient(BaseLLMClient):
    """Anthropic Claude provider."""

    def __init__(self, model: str = DEFAULT_CONFIG.anthropic_model):
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise EnvironmentError("ANTHROPIC_API_KEY is required for Anthropic generation")
        try:
            import anthropic
        except Exception as exc:  # pragma: no cover
            raise ImportError("Install anthropic to use Claude provider: pip install anthropic") from exc
        self.client = anthropic.Anthropic()
        self.model = model

    def generate(self, question: str, context_blocks: list[dict]) -> str:
        context = "\n\n".join(
            f"Source: {block['citation']}\n{block['text']}" for block in context_blocks
        )
        message = self.client.messages.create(
            model=self.model,
            max_tokens=700,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:",
                }
            ],
        )
        return "".join(block.text for block in message.content if getattr(block, "type", "") == "text")


def get_llm_client(provider: str | None = None) -> BaseLLMClient:
    selected_provider = (provider or DEFAULT_CONFIG.llm_provider).lower()
    if selected_provider in {"openai", "gpt"}:
        return OpenAILLMClient()
    if selected_provider in {"anthropic", "claude"}:
        return AnthropicLLMClient()
    if selected_provider in {"local", "offline", "extractive"}:
        return LocalExtractiveLLM()
    raise ValueError(f"Unsupported LLM provider: {selected_provider}")
