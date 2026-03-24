"""Web ingestion helpers."""

from __future__ import annotations

from typing import List

import requests
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.exceptions import WebIngestionError
from app.core.logging import get_logger


def build_documents_from_url(url: str, timeout_seconds: int = 20, session_id: str = "system") -> List[Document]:
    """Fetch a webpage and split it into RAG-ready documents.

    Args:
        url: Target webpage URL.
        timeout_seconds: HTTP timeout used by the loader.
        session_id: Session identifier used in logs.

    Returns:
        A list of chunked documents.

    Raises:
        WebIngestionError: If the URL cannot be fetched or parsed.
    """

    logger = get_logger(__name__, session_id)

    try:
        loader = WebBaseLoader(
            web_paths=[url],
            requests_per_second=1,
            requests_kwargs={
                "timeout": timeout_seconds,
                "headers": {"User-Agent": "web-hybrid-rag-agent/0.1.0"},
            },
        )
        documents = loader.load()
    except requests.RequestException as exc:
        logger.exception("Web ingestion request failed for url=%s", url)
        raise WebIngestionError(f"Failed to fetch webpage: {url}") from exc
    except Exception as exc:
        logger.exception("Web ingestion failed for url=%s", url)
        raise WebIngestionError(f"Failed to load webpage: {url}") from exc

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    split_documents = splitter.split_documents(documents)
    logger.info("Ingested %s chunks from url=%s", len(split_documents), url)
    return split_documents
