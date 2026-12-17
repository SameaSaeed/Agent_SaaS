"""Tenant ownership validation interfaces."""

from typing import Protocol

from shared.schemas.models import TenantContext


class TenantOwnershipValidator(Protocol):
    """Validate tenant ownership of application resources."""

    async def validate_ownership(
        self,
        context: TenantContext,
        resource_type: str,
        resource_id: str,
    ) -> None: ...
