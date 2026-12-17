"""ASGI application export for ``uvicorn app:app``."""

from app.main import app

__all__ = ["app"]
