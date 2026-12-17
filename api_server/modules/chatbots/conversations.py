"""Conversation application service interface."""

from typing import Protocol

from shared.schemas.models import ChatMessage, TenantContext


class ConversationService(Protocol):
    """Manage authorized, tenant-scoped conversations."""

    async def get_messages(
        self,
        context: TenantContext,
        conversation_id: str,
    ) -> tuple[ChatMessage, ...]: ...

    async def delete(
        self,
        context: TenantContext,
        conversation_id: str,
    ) -> None: ...
