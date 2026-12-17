"""Tenant-scoped retrieval interfaces and models."""

from dataclasses import dataclass
from typing import Any, Protocol

from shared.schemas.models import TenantContext, SourceReference


@dataclass(frozen=True)
class RetrievedChunk:
    """Retrieved content with tenant-scoped source metadata."""

    chunk_id: str
    document_id: str
    tenant_id: str
    content: str
    score: float
    metadata: dict[str, Any]


class Retriever(Protocol):
    """Retrieve relevant content under verified tenant context."""

    async def retrieve(
        self,
        context: TenantContext,
        chatbot_id: str,
        query: str,
        top_k: int,
    ) -> tuple[RetrievedChunk, ...]: ...


class ContextBuilder(Protocol):
    """Build bounded model context and source citations."""

    def build(
        self,
        chunks: tuple[RetrievedChunk, ...],
    ) -> tuple[str, tuple[SourceReference, ...]]: ...
