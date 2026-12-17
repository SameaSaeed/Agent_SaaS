"""Tenant-scoped cache and temporary state contracts."""

from typing import Any, Protocol

from shared.schemas.models import TenantContext


class TenantCache(Protocol):
    """Get, set, and remove explicitly expiring tenant cache entries."""

    async def get(self, context: TenantContext, key: str) -> Any | None: ...

    async def set(
        self,
        context: TenantContext,
        key: str,
        value: Any,
        ttl_seconds: int,
    ) -> None: ...

    async def delete(self, context: TenantContext, key: str) -> None: ...
