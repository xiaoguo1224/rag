"""FastAPI application entrypoint."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.dependencies import build_container
from app.api.routes import router
from app.core.logging import configure_logging


def create_app() -> FastAPI:
    """Create the FastAPI application."""

    container = build_container()
    configure_logging(container.settings.log_level)

    application = FastAPI(title=container.settings.app_name)
    application.state.container = container
    frontend_dir = Path(__file__).resolve().parent / "frontend"
    application.mount("/static", StaticFiles(directory=frontend_dir), name="static")
    application.include_router(router)
    return application


app = create_app()
