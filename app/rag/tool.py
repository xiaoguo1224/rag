"""Tool wrapper for the RAG pipeline."""

from __future__ import annotations

import json
from typing import Any, Optional

from langchain_core.documents import Document
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.logging import get_logger
from app.rag.reranker import LocalReranker
from app.rag.vectorstore import build_hybrid_retriever, get_embeddings, get_qdrant_client, load_collection_documents


class RagSearchToolInput(BaseModel):
    """Input schema for the RAG search tool."""

    query: str = Field(description="The user question to answer against the indexed knowledge base.")
    collection_name: Optional[str] = Field(
        default=None,
        description="Optional Qdrant collection name. Falls back to the configured default collection.",
    )


def _serialize_documents(documents: list[Document]) -> str:
    """Serialize documents into a concise JSON string for the agent."""

    payload = [
        {
            "content": document.page_content,
            "metadata": document.metadata,
        }
        for document in documents
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


class RagSearchTool(BaseTool):
    """A LangChain tool that runs hybrid retrieval and reranking."""

    name: str = "hybrid_rag_search"
    description: str = (
        "Use this tool to search the indexed webpage knowledge base. "
        "It returns reranked context passages and metadata as JSON."
    )
    args_schema: type[BaseModel] = RagSearchToolInput

    settings: Settings
    session_id: str = "system"
    default_collection_name: Optional[str] = None

    def _run(self, query: str, collection_name: Optional[str] = None, **kwargs: Any) -> str:
        """Execute the hybrid retrieval pipeline."""

        del kwargs
        logger = get_logger(__name__, self.session_id)
        target_collection = collection_name or self.default_collection_name or self.settings.default_collection_name
        client = get_qdrant_client(self.settings)
        embeddings = get_embeddings(self.settings)
        documents = load_collection_documents(target_collection, settings=self.settings, client=client)
        retriever = build_hybrid_retriever(
            documents=documents,
            collection_name=target_collection,
            settings=self.settings,
            embeddings=embeddings,
            client=client,
        )
        retrieved_documents = retriever.invoke(query)
        reranker = LocalReranker(
            base_url=self.settings.ollama_base_url,
            model_name=self.settings.ollama_rerank_model,
            instruction=self.settings.reranker_instruction,
            timeout_seconds=self.settings.reranker_timeout_seconds,
            top_k=self.settings.default_top_k,
            session_id=self.session_id,
        )
        reranked_documents = list(reranker.compress_documents(retrieved_documents, query=query))
        logger.info(
            "RAG tool retrieved %s documents and reranked to %s",
            len(retrieved_documents),
            len(reranked_documents),
        )
        return _serialize_documents(reranked_documents)


def build_rag_tool(
    settings: Settings,
    session_id: str = "system",
    default_collection_name: Optional[str] = None,
) -> BaseTool:
    """Build the concrete RAG tool."""

    return RagSearchTool(
        settings=settings,
        session_id=session_id,
        default_collection_name=default_collection_name,
    )
