"""Tests for hybrid retrieval construction."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from app.core.config import Settings
from app.rag.vectorstore import build_hybrid_retriever, ensure_collection, get_vector_store


class FakeEmbeddings(Embeddings):
    """Deterministic in-memory embeddings for tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0, 0.5] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0, 0.5]


def test_build_hybrid_retriever_uses_expected_weights(tmp_path: Path) -> None:
    """The ensemble retriever should preserve the configured weights."""

    settings = Settings(QDRANT_PATH=tmp_path / "qdrant", CHAT_HISTORY_DB_PATH=tmp_path / "chat.db")
    client = QdrantClient(path=str(settings.qdrant_path))
    embeddings = FakeEmbeddings()
    ensure_collection(client=client, collection_name="docs", embeddings=embeddings)
    vector_store = get_vector_store(client=client, collection_name="docs", embeddings=embeddings)
    documents = [
        Document(page_content="rag systems blend dense retrieval", metadata={"source": "a"}),
        Document(page_content="bm25 is the sparse retriever", metadata={"source": "b"}),
    ]
    vector_store.add_documents(documents=documents, ids=[str(uuid4()), str(uuid4())])

    retriever = build_hybrid_retriever(
        documents=documents,
        collection_name="docs",
        settings=settings,
        embeddings=embeddings,
        client=client,
    )

    assert retriever.weights == [0.4, 0.6]
    assert len(retriever.retrievers) == 2
