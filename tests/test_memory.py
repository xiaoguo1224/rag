"""Tests for session memory helpers."""

from __future__ import annotations

from pathlib import Path

from app.memory.history import get_session_history
from app.memory.session import build_compound_session_id


def test_get_session_history_is_physically_isolated(tmp_path: Path) -> None:
    """Different compound session ids should store separate message histories."""

    db_path = tmp_path / "chat_history.db"
    history_one = get_session_history("user_alice_session_demo", db_path=db_path)
    history_two = get_session_history("user_bob_session_demo", db_path=db_path)

    history_one.add_user_message("hello from alice")
    history_two.add_user_message("hello from bob")

    assert len(history_one.messages) == 1
    assert len(history_two.messages) == 1
    assert history_one.messages[0].content == "hello from alice"
    assert history_two.messages[0].content == "hello from bob"


def test_build_compound_session_id() -> None:
    """Compound session ids should be deterministic."""

    assert build_compound_session_id("alice", "demo") == "user_alice_session_demo"
