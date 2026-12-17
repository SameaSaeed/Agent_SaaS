"""Conversation endpoints."""

from uuid import uuid4

from fastapi import APIRouter

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.get("/new")
async def create_conversation() -> dict[str, str]:
    """Create and return a new unique conversation ID."""
    return {"conversation_id": str(uuid4())}
