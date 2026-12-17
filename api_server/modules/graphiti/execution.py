"""Graph execution service contracts."""

from collections.abc import AsyncIterator
from typing import Protocol

from shared.schemas.models import TenantContext
from modules.graphiti.state import ChatGraphState


class GraphExecutionService(Protocol):
    """Invoke or stream a tenant-authorized graph execution."""

    async def invoke(
        self,
        context: TenantContext,
        thread_id: str,
        state: ChatGraphState,
    ) -> ChatGraphState: ...

    def stream(
        self,
        context: TenantContext,
        thread_id: str,
        state: ChatGraphState,
    ) -> AsyncIterator[dict[str, object]]: ...
