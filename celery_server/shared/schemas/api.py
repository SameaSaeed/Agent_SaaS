"""Shared HTTP error response schema."""

from pydantic import BaseModel


class ErrorResponse(BaseModel):
    """Safe client-facing error response."""

    code: str
    message: str
    request_id: str | None = None
