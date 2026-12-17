"""Typed graph state declarations."""

from typing import TypedDict

from shared.schemas.models import ChatMessage, SourceReference


class ChatGraphState(TypedDict, total=False):
    """Minimal state exchanged by chatbot workflow nodes."""

    tenant_id: str
    chatbot_id: str
    conversation_id: str
    messages: list[ChatMessage]
    query: str
    context: str
    sources: list[SourceReference]
    answer: str
    error_code: str
