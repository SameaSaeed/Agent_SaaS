"""Tenant-scoped conversation memory interface."""

from typing import Protocol

from shared.schemas.models import ChatMessage, TenantContext


class ConversationMemory(Protocol):
    """Read and update authorized conversation memory."""

    async def load(
        self,
        context: TenantContext,
        conversation_id: str,
    ) -> tuple[ChatMessage, ...]: ...

    async def save(
        self,
        context: TenantContext,
        conversation_id: str,
        messages: tuple[ChatMessage, ...],
    ) -> None: ...

    async def delete(self, context: TenantContext, conversation_id: str) -> None: ...
