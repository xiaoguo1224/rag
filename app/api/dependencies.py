"""Application service container."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings, get_settings


@dataclass(slots=True)
class ApplicationContainer:
    """A thin service container around shared settings."""

    settings: Settings


def build_container() -> ApplicationContainer:
    """Create the application container."""

    return ApplicationContainer(settings=get_settings())
