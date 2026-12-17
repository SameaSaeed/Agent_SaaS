"""Central application logging configuration."""

from __future__ import annotations

import logging
from typing import Final

_CONFIGURED: Final[str] = "_saas_chatbot_logging_configured"
_FORMAT: Final[str] = "%(asctime)s %(levelname)s [%(name)s] %(message)s"


def configure_logging(level: str = "INFO") -> None:
    """Configure the root logger once with a consistent failure-friendly format."""
    root = logging.getLogger()
    if getattr(root, _CONFIGURED, False):
        root.setLevel(_resolve_level(level))
        return

    resolved = _resolve_level(level)
    root.setLevel(resolved)

    handler = logging.StreamHandler()
    handler.setLevel(resolved)
    handler.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(handler)

    # Uvicorn's own loggers keep their handlers and do not propagate to root;
    # forcing propagation would print every server log line twice.

    setattr(root, _CONFIGURED, True)


def _resolve_level(level: str) -> int:
    return getattr(logging, str(level).upper(), logging.INFO)
