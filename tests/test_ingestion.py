"""Tests for webpage ingestion."""

from __future__ import annotations

import pytest
import requests
from langchain_core.documents import Document

from app.core.exceptions import WebIngestionError
from app.rag import ingestion


def test_build_documents_from_url_splits_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ingestion helper should split documents into multiple chunks."""

    class FakeLoader:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def load(self) -> list[Document]:
            return [Document(page_content="a" * 1800, metadata={"source": "https://example.com"})]

    monkeypatch.setattr(ingestion, "WebBaseLoader", FakeLoader)
    documents = ingestion.build_documents_from_url("https://example.com")
    assert len(documents) >= 2


def test_build_documents_from_url_wraps_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loader failures should be surfaced as WebIngestionError."""

    class FakeLoader:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def load(self) -> list[Document]:
            raise requests.RequestException("boom")

    monkeypatch.setattr(ingestion, "WebBaseLoader", FakeLoader)

    with pytest.raises(WebIngestionError):
        ingestion.build_documents_from_url("https://example.com")
