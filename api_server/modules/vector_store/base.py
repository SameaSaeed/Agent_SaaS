"""Tenant-aware vector store interface."""

from typing import Any, Protocol

from shared.schemas.models import TenantContext
from modules.retrieval.base import RetrievedChunk
from modules.chunking.base import TextChunk


class VectorStore(Protocol):
    """Store and search tenant-scoped document vectors."""

    async def upsert(
        self,
        context: TenantContext,
        chunks: tuple[TextChunk, ...],
        vectors: list[list[float]],
    ) -> None: ...

    async def search(
        self,
        context: TenantContext,
        vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> tuple[RetrievedChunk, ...]: ...

    async def delete_document(
        self,
        context: TenantContext,
        document_id: str,
    ) -> None: ...
