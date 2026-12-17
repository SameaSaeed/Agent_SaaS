"""Shared response helpers for API routes."""

from shared.schemas.api import ErrorResponse


def coming_soon_response(feature: str) -> ErrorResponse:
    """Return a consistent response for planned, unimplemented endpoints."""
    return ErrorResponse(code="coming_soon", message=f"{feature} is coming soon.")
