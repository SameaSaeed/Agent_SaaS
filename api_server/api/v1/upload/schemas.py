"""Upload API request and response schemas."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class UploadItemResponse(BaseModel):
    """Safe status and metadata for one upload item."""

    id: str | None = None
    source_type: Literal["file", "zip", "url"]
    source_url: str | None = None
    filename: str
    content_type: str
    size_bytes: int
    status: Literal["pending", "completed", "failed"]
    failure_code: str | None = None
    created_at: datetime


class UploadBatchResponse(BaseModel):
    """Per-item outcomes for one multipart upload request."""

    uploaded_count: int
    failed_count: int
    items: list[UploadItemResponse]
