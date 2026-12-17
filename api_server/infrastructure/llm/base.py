"""Chat model interface and generation models."""

from dataclasses import dataclass
from typing import Any, Protocol

from shared.schemas.models import ChatMessage


@dataclass(frozen=True)
class GenerationRequest:
    """Model input, generation settings, and safe metadata."""

    messages: tuple[ChatMessage, ...]
    model_name: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class GenerationResult:
    """Generated answer and usage metadata."""

    message: ChatMessage
    provider: str
    model_name: str
    usage: dict[str, int]


class ChatModel(Protocol):
    """Provider-independent chat generation interface."""

    async def generate(self, request: GenerationRequest) -> GenerationResult: ...

    async def stream(self, request: GenerationRequest) -> object: ...
