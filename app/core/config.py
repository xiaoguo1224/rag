"""Application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    app_name: str = Field(default="Web Hybrid RAG Agent", alias="APP_NAME")
    app_host: str = Field(default="127.0.0.1", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_chat_model: str = Field(default="qwen3:8b", alias="OLLAMA_CHAT_MODEL")
    ollama_embedding_model: str = Field(default="bge-m3:latest", alias="OLLAMA_EMBEDDING_MODEL")
    ollama_rerank_model: str = Field(
        default="dengcao/Qwen3-Reranker-4B:Q4_K_M",
        alias="OLLAMA_RERANK_MODEL",
    )
    reranker_timeout_seconds: float = Field(default=30.0, alias="RERANKER_TIMEOUT_SECONDS")
    reranker_instruction: str = Field(
        default="Given a web search query, score whether the document helps answer it.",
        alias="RERANKER_INSTRUCTION",
    )
    web_loader_timeout_seconds: int = Field(default=20, alias="WEB_LOADER_TIMEOUT_SECONDS")
    default_top_k: int = Field(default=4, alias="DEFAULT_TOP_K")
    default_collection_name: str = Field(default="default_knowledge_base", alias="DEFAULT_COLLECTION_NAME")
    qdrant_path: Path = Field(default=Path("./data/qdrant"), alias="QDRANT_PATH")
    chat_history_db_path: Path = Field(default=Path("./data/chat_history.db"), alias="CHAT_HISTORY_DB_PATH")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings instance."""

    return Settings()
