"""Tests for the Ollama-based reranker."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from app.core.exceptions import RerankerError
from app.rag.reranker import LocalReranker


def test_local_reranker_returns_top_k(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reranker should sort and trim documents according to scores."""

    class FakeChatOllama:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def with_structured_output(self, schema):
            del schema

            def score(payload):
                return type("Score", (), {"score": 0.95 if "second" in payload.messages[-1].content else 0.25})()

            return RunnableLambda(score)

    monkeypatch.setattr("app.rag.reranker.ChatOllama", FakeChatOllama)
    reranker = LocalReranker(
        base_url="http://localhost:11434",
        model_name="reranker-model",
        instruction="rank docs",
        top_k=1,
    )
    ranked = reranker.compress_documents(
        [Document(page_content="first"), Document(page_content="second")],
        query="q",
    )
    assert len(ranked) == 1
    assert ranked[0].page_content == "second"


def test_local_reranker_wraps_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Timeouts should raise a domain-specific error."""

    class FakeChatOllama:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def with_structured_output(self, schema):
            del schema
            return RunnableLambda(lambda _: (_ for _ in ()).throw(RuntimeError("boom")))

    monkeypatch.setattr("app.rag.reranker.ChatOllama", FakeChatOllama)
    reranker = LocalReranker(
        base_url="http://localhost:11434",
        model_name="reranker-model",
        instruction="rank docs",
        top_k=1,
    )

    with pytest.raises(RerankerError):
        reranker.compress_documents([Document(page_content="first")], query="q")
