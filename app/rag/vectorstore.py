"""Qdrant and hybrid retrieval helpers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Optional
from uuid import uuid4

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.core.config import Settings
from app.core.exceptions import RetrieverError
from app.core.logging import get_logger


def get_embeddings(settings: Settings) -> Embeddings:
    """Build the Ollama embedding model."""

    return OllamaEmbeddings(model=settings.ollama_embedding_model, base_url=settings.ollama_base_url)


def get_qdrant_client(settings: Settings) -> QdrantClient:
    """Create a local persistent Qdrant client."""

    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_path))


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    embeddings: Embeddings,
) -> None:
    """Create the Qdrant collection when it does not exist."""

    existing_collections = {item.name for item in client.get_collections().collections}
    if collection_name in existing_collections:
        return

    sample_vector = embeddings.embed_query("dimension_probe")
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=len(sample_vector), distance=models.Distance.COSINE),
    )


def get_vector_store(
    client: QdrantClient,
    collection_name: str,
    embeddings: Embeddings,
) -> QdrantVectorStore:
    """Create a vector store instance for a collection."""

    return QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
        validate_embeddings=False,
    )


def store_documents(
    documents: list[Document],
    collection_name: str,
    settings: Settings,
    embeddings: Optional[Embeddings] = None,
    client: Optional[QdrantClient] = None,
    session_id: str = "system",
) -> list[str]:
    """Store documents in Qdrant and return created ids."""

    logger = get_logger(__name__, session_id)
    embeddings = embeddings or get_embeddings(settings)
    client = client or get_qdrant_client(settings)

    ensure_collection(client=client, collection_name=collection_name, embeddings=embeddings)
    vector_store = get_vector_store(client=client, collection_name=collection_name, embeddings=embeddings)

    ids = [str(uuid4()) for _ in documents]
    inserted_ids = vector_store.add_documents(documents=documents, ids=ids)
    logger.info("Stored %s documents into collection=%s", len(inserted_ids), collection_name)
    return inserted_ids


def _payload_to_documents(points: Iterable[Any]) -> list[Document]:
    """Convert Qdrant payloads back into LangChain documents."""

    documents: list[Document] = []
    for point in points:
        payload = point.payload or {}
        documents.append(
            Document(
                page_content=payload.get("page_content", ""),
                metadata=payload.get("metadata", {}),
            )
        )
    return documents


def load_collection_documents(
    collection_name: str,
    settings: Settings,
    client: Optional[QdrantClient] = None,
) -> list[Document]:
    """Load all documents from a Qdrant collection."""

    client = client or get_qdrant_client(settings)
    points, _ = client.scroll(collection_name=collection_name, with_payload=True, limit=10_000)
    return _payload_to_documents(points)


def build_hybrid_retriever(
    documents: list[Document],
    collection_name: str,
    settings: Settings,
    embeddings: Optional[Embeddings] = None,
    client: Optional[QdrantClient] = None,
    top_k: Optional[int] = None,
) -> EnsembleRetriever:
    """Build the weighted hybrid retriever."""

    if not documents:
        raise RetrieverError(f"No documents found in collection: {collection_name}")

    embeddings = embeddings or get_embeddings(settings)
    client = client or get_qdrant_client(settings)
    vector_store = get_vector_store(client=client, collection_name=collection_name, embeddings=embeddings)
    dense_retriever = vector_store.as_retriever(search_kwargs={"k": top_k or settings.default_top_k})
    sparse_retriever = BM25Retriever.from_documents(documents)
    sparse_retriever.k = top_k or settings.default_top_k

    return EnsembleRetriever(
        retrievers=[sparse_retriever, dense_retriever],
        weights=[0.4, 0.6],
    )
