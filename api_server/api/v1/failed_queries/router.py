"""Failed-query management placeholder endpoints."""

from fastapi import APIRouter, status

from api.v1.responses import coming_soon_response
from shared.schemas.api import ErrorResponse

router = APIRouter(prefix="/failed-queries", tags=["failed queries"])


@router.get(
    "",
    response_model=ErrorResponse,
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="List failed queries (coming soon)",
)
async def list_failed_queries() -> ErrorResponse:
    """Placeholder for listing tenant-scoped failed queries."""
    return coming_soon_response("Failed-query list")


@router.post(
    "",
    response_model=ErrorResponse,
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Create a failed query (coming soon)",
)
async def create_failed_query() -> ErrorResponse:
    """Placeholder for recording a failed query."""
    return coming_soon_response("Failed-query creation")


@router.get(
    "/{failed_query_id}",
    response_model=ErrorResponse,
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Get a failed query (coming soon)",
)
async def get_failed_query(failed_query_id: str) -> ErrorResponse:
    """Placeholder for reading a tenant-scoped failed query."""
    return coming_soon_response("Failed-query details")


@router.patch(
    "/{failed_query_id}",
    response_model=ErrorResponse,
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Update a failed query (coming soon)",
)
async def update_failed_query(failed_query_id: str) -> ErrorResponse:
    """Placeholder for updating a failed query or its resolution state."""
    return coming_soon_response("Failed-query update")


@router.delete(
    "/{failed_query_id}",
    response_model=ErrorResponse,
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Delete a failed query (coming soon)",
)
async def delete_failed_query(failed_query_id: str) -> ErrorResponse:
    """Placeholder for deleting a tenant-scoped failed query."""
    return coming_soon_response("Failed-query deletion")
