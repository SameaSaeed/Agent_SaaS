"""Liveness and basic readiness checks."""

import logging

from fastapi import APIRouter
from sqlalchemy import text

from infrastructure.database.session import SessionLocal

router = APIRouter(prefix="/health", tags=["health"])
logger = logging.getLogger(__name__)


@router.get("", summary="Health check")
async def health() -> dict[str, str]:
    """Return liveness; include database readiness when reachable."""
    try:
        session = SessionLocal()
        try:
            session.execute(text("SELECT 1"))
        finally:
            session.close()
        return {"status": "ok", "database": "ok"}
    except Exception:
        logger.warning("Health check degraded: database unavailable", exc_info=True)
        return {"status": "degraded", "database": "unavailable"}
