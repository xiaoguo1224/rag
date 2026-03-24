"""Chat history persistence."""

from __future__ import annotations

from pathlib import Path

from langchain_community.chat_message_histories import SQLChatMessageHistory


def get_session_history(session_id: str, db_path: Path = Path("./data/chat_history.db")) -> SQLChatMessageHistory:
    """Return a persisted SQL chat history for the given session.

    Args:
        session_id: Fully qualified session id, such as `user_alice_session_demo`.
        db_path: SQLite database location.

    Returns:
        A SQL-backed chat history object.
    """

    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = f"sqlite:///{db_path.as_posix()}"
    return SQLChatMessageHistory(session_id=session_id, connection=connection)
