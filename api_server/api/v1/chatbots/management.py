"""Chatbot management placeholder endpoints."""

from fastapi import APIRouter, status

from api.v1.responses import coming_soon_response
from shared.schemas.api import ErrorResponse

router = APIRouter(prefix="/chatbots", tags=["chatbots"])


@router.get(
    "",
    response_model=ErrorResponse,
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="List chatbots (coming soon)",
)
async def list_chatbots() -> ErrorResponse:
    """Placeholder for listing the caller's tenant-owned chatbots."""
    return coming_soon_response("Chatbot list")


@router.post(
    "",
    response_model=ErrorResponse,
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Create a chatbot (coming soon)",
)
async def create_chatbot() -> ErrorResponse:
    """Placeholder for creating a tenant-owned chatbot."""
    return coming_soon_response("Chatbot creation")


@router.get(
    "/{chatbot_id}",
    response_model=ErrorResponse,
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Get a chatbot (coming soon)",
)
async def get_chatbot(chatbot_id: str) -> ErrorResponse:
    """Placeholder for reading a tenant-owned chatbot."""
    return coming_soon_response("Chatbot details")


@router.patch(
    "/{chatbot_id}",
    response_model=ErrorResponse,
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Update a chatbot (coming soon)",
)
async def update_chatbot(chatbot_id: str) -> ErrorResponse:
    """Placeholder for updating a tenant-owned chatbot."""
    return coming_soon_response("Chatbot update")


@router.delete(
    "/{chatbot_id}",
    response_model=ErrorResponse,
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Delete a chatbot (coming soon)",
)
async def delete_chatbot(chatbot_id: str) -> ErrorResponse:
    """Placeholder for deleting a tenant-owned chatbot."""
    return coming_soon_response("Chatbot deletion")


@router.post(
    "/{chatbot_id}/activate",
    response_model=ErrorResponse,
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Activate a chatbot (coming soon)",
)
async def activate_chatbot(chatbot_id: str) -> ErrorResponse:
    """Placeholder for activating a tenant-owned chatbot."""
    return coming_soon_response("Chatbot activation")


@router.post(
    "/{chatbot_id}/deactivate",
    response_model=ErrorResponse,
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Deactivate a chatbot (coming soon)",
)
async def deactivate_chatbot(chatbot_id: str) -> ErrorResponse:
    """Placeholder for deactivating a tenant-owned chatbot."""
    return coming_soon_response("Chatbot deactivation")
