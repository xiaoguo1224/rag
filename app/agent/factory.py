"""Agent builder functions."""

from __future__ import annotations

from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.language_models import BaseLanguageModel
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

from app.core.config import Settings
from app.rag.tool import build_rag_tool


def build_llm(settings: Settings) -> BaseLanguageModel:
    """Create the chat model used by the agent."""

    return ChatOllama(model=settings.ollama_chat_model, base_url=settings.ollama_base_url, temperature=0)


def build_agent_executor(
    settings: Settings,
    session_id: str = "system",
    default_collection_name: str | None = None,
) -> AgentExecutor:
    """Create an AgentExecutor without invoking it."""

    llm = build_llm(settings)
    tools = [
        build_rag_tool(
            settings=settings,
            session_id=session_id,
            default_collection_name=default_collection_name,
        )
    ]
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful RAG assistant. Use tools whenever the answer depends on indexed webpages. "
                "You have access to the following tools:\n\n{tools}\n\n"
                "Use this format:\n"
                "Question: the input question you must answer\n"
                "Thought: you should always think about what to do\n"
                "Action: the action to take, should be one of [{tool_names}]\n"
                "Action Input: the input to the action\n"
                "Observation: the result of the action\n"
                "... (this Thought/Action/Action Input/Observation can repeat N times)\n"
                "Thought: I now know the final answer\n"
                "Final Answer: the final answer to the original input question",
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "Question: {input}\nThought:{agent_scratchpad}"),
        ]
    )
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=False, handle_parsing_errors=True)
