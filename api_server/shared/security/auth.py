"""Authentication and authorization interfaces."""

from typing import Protocol

from shared.schemas.models import TenantContext


class Authenticator(Protocol):
    """Verify request credentials and resolve the actor."""

    async def authenticate(self, credentials: object) -> TenantContext: ...


class Authorizer(Protocol):
    """Check whether an actor may perform an operation."""

    async def authorize(
        self,
        context: TenantContext,
        action: str,
        resource_id: str | None = None,
    ) -> bool: ...
