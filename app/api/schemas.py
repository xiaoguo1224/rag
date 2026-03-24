"""Pydantic API schemas."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field, HttpUrl


class IngestWebRequest(BaseModel):
    """Request schema for webpage ingestion."""

    url: HttpUrl
    collection_name: Optional[str] = None


class IngestWebResponse(BaseModel):
    """Response schema for webpage ingestion."""

    collection_name: str
    chunk_count: int
    document_ids: list[str]


class ChatRequest(BaseModel):
    """Request schema for chat."""

    user_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    collection_name: Optional[str] = None


class ChatResponse(BaseModel):
    """Response schema for chat."""

    answer: str
    session_id: str
    sources: list[dict[str, Any]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Response schema for health checks."""

    status: str
    app_name: str
    qdrant_path: str
    chat_history_db_path: str
    ollama_base_url: str
    ollama_rerank_model: str
