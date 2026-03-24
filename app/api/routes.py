"""FastAPI routes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from app.api.dependencies import ApplicationContainer
from app.api.schemas import ChatRequest, ChatResponse, HealthResponse, IngestWebRequest, IngestWebResponse
from app.core.exceptions import AgentExecutionError, RetrieverError, RerankerError, WebIngestionError
from app.core.logging import get_logger
from app.memory.session import build_chat_runnable, build_compound_session_id
from app.rag.ingestion import build_documents_from_url
from app.rag.vectorstore import store_documents


router = APIRouter()
FRONTEND_INDEX = Path(__file__).resolve().parents[1] / "frontend" / "index.html"


def get_container(request: Request) -> ApplicationContainer:
    """Return the application container from app state."""

    return request.app.state.container


@router.get("/health", response_model=HealthResponse)
def health(container: ApplicationContainer = Depends(get_container)) -> HealthResponse:
    """Return service health information."""

    settings = container.settings
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    settings.chat_history_db_path.parent.mkdir(parents=True, exist_ok=True)
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        qdrant_path=str(settings.qdrant_path),
        chat_history_db_path=str(settings.chat_history_db_path),
        ollama_base_url=settings.ollama_base_url,
        ollama_rerank_model=settings.ollama_rerank_model,
    )


@router.get("/", include_in_schema=False)
def frontend() -> FileResponse:
    """Serve the bundled frontend."""

    return FileResponse(FRONTEND_INDEX)


@router.post("/ingest/web", response_model=IngestWebResponse)
def ingest_web(
    payload: IngestWebRequest,
    container: ApplicationContainer = Depends(get_container),
) -> IngestWebResponse:
    """Ingest a webpage into the knowledge base."""

    settings = container.settings
    logger = get_logger(__name__, "system")
    collection_name = payload.collection_name or settings.default_collection_name

    try:
        documents = build_documents_from_url(
            url=str(payload.url),
            timeout_seconds=settings.web_loader_timeout_seconds,
            session_id="system",
        )
        document_ids = store_documents(
            documents=documents,
            collection_name=collection_name,
            settings=settings,
            session_id="system",
        )
    except WebIngestionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except RetrieverError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected ingestion failure")
        raise HTTPException(status_code=500, detail="Unexpected ingestion failure.") from exc

    return IngestWebResponse(
        collection_name=collection_name,
        chunk_count=len(documents),
        document_ids=document_ids,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    container: ApplicationContainer = Depends(get_container),
) -> ChatResponse:
    """Run the session-aware chat agent."""

    settings = container.settings
    compound_session_id = build_compound_session_id(payload.user_id, payload.session_id)
    logger = get_logger(__name__, compound_session_id)

    try:
        runnable = build_chat_runnable(
            settings=settings,
            session_id=compound_session_id,
            default_collection_name=payload.collection_name,
        )
        agent_input: dict[str, Any] = {"input": payload.message}
        result = runnable.invoke(
            agent_input,
            config={"configurable": {"session_id": compound_session_id}},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RerankerError, RetrieverError, WebIngestionError, AgentExecutionError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected chat failure")
        raise HTTPException(status_code=500, detail="Unexpected chat failure.") from exc

    output = result.get("output", "")
    sources = _extract_sources_from_output(output)
    return ChatResponse(answer=output, session_id=compound_session_id, sources=sources)


def _extract_sources_from_output(output: str) -> list[dict[str, Any]]:
    """Best-effort JSON extraction for source blocks produced by the tool."""

    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []
