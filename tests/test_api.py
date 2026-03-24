"""API tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.api.dependencies import ApplicationContainer
from app.main import create_app


def test_health_endpoint(tmp_path: Path) -> None:
    """Health endpoint should expose the configured paths."""

    app = create_app()
    app.state.container = ApplicationContainer(
        settings=app.state.container.settings.model_copy(
            update={
                "qdrant_path": tmp_path / "qdrant",
                "chat_history_db_path": tmp_path / "chat_history.db",
            }
        )
    )
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "ollama_rerank_model" in body


def test_chat_endpoint_uses_compound_session_id(monkeypatch, tmp_path: Path) -> None:
    """Chat endpoint should return the formatted compound session id."""

    app = create_app()
    app.state.container = ApplicationContainer(
        settings=app.state.container.settings.model_copy(
            update={
                "qdrant_path": tmp_path / "qdrant",
                "chat_history_db_path": tmp_path / "chat_history.db",
            }
        )
    )

    class FakeRunnable:
        def invoke(self, payload, config):
            assert payload["input"] == "hello"
            assert config["configurable"]["session_id"] == "user_alice_session_demo"
            return {"output": "answer"}

    monkeypatch.setattr(
        "app.api.routes.build_chat_runnable",
        lambda settings, session_id, default_collection_name=None: FakeRunnable(),
    )
    client = TestClient(app)

    response = client.post(
        "/chat",
        json={"user_id": "alice", "session_id": "demo", "message": "hello"},
    )
    assert response.status_code == 200
    assert response.json()["session_id"] == "user_alice_session_demo"


def test_ingest_endpoint_returns_chunk_metadata(monkeypatch, tmp_path: Path) -> None:
    """Ingest endpoint should return chunk count and stored ids."""

    app = create_app()
    app.state.container = ApplicationContainer(
        settings=app.state.container.settings.model_copy(
            update={
                "qdrant_path": tmp_path / "qdrant",
                "chat_history_db_path": tmp_path / "chat_history.db",
            }
        )
    )
    monkeypatch.setattr("app.api.routes.build_documents_from_url", lambda url, timeout_seconds, session_id: [1, 2, 3])
    monkeypatch.setattr("app.api.routes.store_documents", lambda documents, collection_name, settings, session_id: ["a", "b", "c"])

    client = TestClient(app)
    response = client.post("/ingest/web", json={"url": "https://example.com"})
    assert response.status_code == 200
    body = response.json()
    assert body["chunk_count"] == 3
    assert body["document_ids"] == ["a", "b", "c"]


def test_frontend_root_serves_index() -> None:
    """Root route should serve the bundled frontend."""

    app = create_app()
    client = TestClient(app)

    response = client.get("/")
    assert response.status_code == 200
    assert "Web Hybrid RAG Agent" in response.text
