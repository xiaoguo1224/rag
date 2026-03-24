"""Custom application exceptions."""


class AppError(Exception):
    """Base exception for domain-specific failures."""


class WebIngestionError(AppError):
    """Raised when webpage ingestion fails."""


class RetrieverError(AppError):
    """Raised when hybrid retrieval setup fails."""


class RerankerError(AppError):
    """Raised when the local reranker request fails."""


class AgentExecutionError(AppError):
    """Raised when the agent execution fails."""
