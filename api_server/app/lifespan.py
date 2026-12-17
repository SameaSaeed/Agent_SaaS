"""Application startup and shutdown lifecycle hooks."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from infrastructure.database.session import engine
from shared.config.config import settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app) -> AsyncIterator[None]:
    """Log the runtime infrastructure choice and release DB connections on shutdown."""
    logger.info(f"API server starting: database={settings.database_description} redis={settings.redis_description}")
    yield
    engine.dispose()
