"""Dashboard and analytics placeholder endpoints."""

from fastapi import APIRouter, status

from api.v1.responses import coming_soon_response
from shared.schemas.api import ErrorResponse

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


@router.get(
    "",
    response_model=ErrorResponse,
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Dashboard overview (coming soon)",
)
async def get_dashboard_overview() -> ErrorResponse:
    """Placeholder for tenant-scoped chatbot and training overview metrics."""
    return coming_soon_response("Dashboard overview")


@router.get(
    "/analytics",
    response_model=ErrorResponse,
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Dashboard analytics (coming soon)",
)
async def get_dashboard_analytics() -> ErrorResponse:
    """Placeholder for tenant-scoped chatbot usage and analytics."""
    return coming_soon_response("Dashboard analytics")
