"""Session-aware runnable helpers."""

from __future__ import annotations

import re
from collections.abc import Callable

from langchain_core.runnables.history import RunnableWithMessageHistory

from app.agent.factory import build_agent_executor
from app.core.config import Settings
from app.memory.history import get_session_history


SESSION_SAFE_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def build_compound_session_id(user_id: str, session_id: str) -> str:
    """Create a physically isolated session identifier."""

    if not SESSION_SAFE_PATTERN.match(user_id):
        raise ValueError("user_id must contain only letters, numbers, underscore, or hyphen.")
    if not SESSION_SAFE_PATTERN.match(session_id):
        raise ValueError("session_id must contain only letters, numbers, underscore, or hyphen.")
    return f"user_{user_id}_session_{session_id}"


def build_chat_runnable(
    settings: Settings,
    session_id: str = "system",
    default_collection_name: str | None = None,
    history_factory: Callable[..., object] | None = None,
) -> RunnableWithMessageHistory:
    """Wrap the agent executor with persistent message history."""

    executor = build_agent_executor(
        settings=settings,
        session_id=session_id,
        default_collection_name=default_collection_name,
    )

    def _history_factory(compound_session_id: str):
        return (history_factory or get_session_history)(
            compound_session_id,
            db_path=settings.chat_history_db_path,
        )

    return RunnableWithMessageHistory(
        runnable=executor,
        get_session_history=_history_factory,
        input_messages_key="input",
        history_messages_key="chat_history",
    )
