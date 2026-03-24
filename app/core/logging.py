"""Logging configuration helpers."""

from __future__ import annotations

import logging
from typing import Any


class SessionContextFilter(logging.Filter):
    """Ensure every log record includes a session identifier."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Attach a default session_id when one is not present."""

        if not hasattr(record, "session_id"):
            record.session_id = "system"
        return True


def configure_logging(log_level: str) -> None:
    """Configure application-wide logging."""

    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | session_id=%(session_id)s | %(name)s | %(message)s"
        )
    )
    handler.addFilter(SessionContextFilter())

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level.upper())


def get_logger(name: str, session_id: str = "system") -> logging.LoggerAdapter[Any]:
    """Return a contextual logger adapter bound to a session."""

    return logging.LoggerAdapter(logging.getLogger(name), extra={"session_id": session_id})
