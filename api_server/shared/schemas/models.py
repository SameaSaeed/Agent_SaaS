"""Canonical domain models for application services."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class TenantContext:
    tenant_id: str
    user_id: str
    roles: tuple[str, ...] = ()


@dataclass(frozen=True)
class DocumentReference:
    document_id: str
    tenant_id: str
    version_id: str | None = None


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str
    created_at: datetime | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class SourceReference:
    document_id: str
    chunk_id: str
    title: str | None = None
    page_number: int | None = None
