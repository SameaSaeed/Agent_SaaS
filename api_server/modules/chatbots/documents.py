"""Document application service interface."""

from typing import Protocol

from shared.schemas.models import DocumentReference, TenantContext


class DocumentService(Protocol):
    """Coordinate tenant-scoped document operations."""

    async def ingest(
        self,
        context: TenantContext,
        filename: str,
        content: bytes,
    ) -> DocumentReference: ...

    async def delete(
        self,
        context: TenantContext,
        document_id: str,
    ) -> None: ...
