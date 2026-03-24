"""Ollama-based reranker implementation."""

from __future__ import annotations

from typing import Optional, Sequence

from langchain_core.callbacks import Callbacks
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from app.core.exceptions import RerankerError
from app.core.logging import get_logger


class RerankScore(BaseModel):
    """Structured score emitted by the reranker model."""

    score: float = Field(ge=0.0, le=1.0, description="Relevance score between 0.0 and 1.0.")


class LocalReranker(BaseDocumentCompressor):
    """Call an Ollama reranker model and return the highest-scoring documents."""

    base_url: str
    model_name: str
    instruction: str
    timeout_seconds: float = 30.0
    top_k: int = 4
    session_id: str = "system"

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Optional[Callbacks] = None,
    ) -> Sequence[Document]:
        """Rerank documents for a query."""

        del callbacks
        logger = get_logger(__name__, self.session_id)
        if not documents:
            return []

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a document reranker. "
                    "Return only a normalized relevance score between 0.0 and 1.0.",
                ),
                (
                    "human",
                    "Instruction: {instruction}\n"
                    "Query: {query}\n"
                    "Document: {document}\n"
                    "Score how helpful this document is for answering the query.",
                ),
            ]
        )
        llm = ChatOllama(
            model=self.model_name,
            base_url=self.base_url,
            temperature=0,
            client_kwargs={"timeout": self.timeout_seconds},
        )
        chain = prompt | llm.with_structured_output(RerankScore)

        scored_items: list[tuple[float, Document]] = []
        try:
            for document in documents:
                response = chain.invoke(
                    {
                        "instruction": self.instruction,
                        "query": query,
                        "document": document.page_content,
                    }
                )
                scored_items.append((float(response.score), document))
        except Exception as exc:
            logger.exception("Ollama reranker request failed")
            raise RerankerError("Ollama reranker request failed.") from exc

        ranked_documents = [
            document
            for _, document in sorted(scored_items, key=lambda item: item[0], reverse=True)[: self.top_k]
        ]
        logger.info("Reranked %s documents with model=%s", len(documents), self.model_name)
        return ranked_documents
