"""Tests for RunnableWithMessageHistory integration."""

from __future__ import annotations

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory


def test_runnable_with_message_history_injects_previous_messages() -> None:
    """The wrapper should inject chat history on subsequent turns."""

    histories: dict[str, InMemoryChatMessageHistory] = {}

    def get_history(session_id: str) -> InMemoryChatMessageHistory:
        return histories.setdefault(session_id, InMemoryChatMessageHistory())

    runnable = RunnableLambda(
        lambda payload: {
            "output": f"history={len(payload['chat_history'])};input={payload['input']}"
        }
    )
    wrapped = RunnableWithMessageHistory(
        runnable=runnable,
        get_session_history=get_history,
        input_messages_key="input",
        output_messages_key="output",
        history_messages_key="chat_history",
    )

    first = wrapped.invoke({"input": "hello"}, config={"configurable": {"session_id": "demo"}})
    second = wrapped.invoke({"input": "again"}, config={"configurable": {"session_id": "demo"}})

    assert first["output"] == "history=0;input=hello"
    assert second["output"] == "history=2;input=again"
