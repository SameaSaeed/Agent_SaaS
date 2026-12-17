"""Normalize LangChain chat models to the application's generation contract."""

import logging
from typing import Any

from infrastructure.llm.base import GenerationRequest, GenerationResult
from shared.exceptions.exceptions import ProviderError
from shared.schemas.models import ChatMessage
from shared.utils.retry import retry_async

logger = logging.getLogger(__name__)


class LangChainChatModelAdapter:
    """Adapt a LangChain chat model to the application ChatModel protocol."""

    def __init__(self, model: Any, *, provider: str, model_name: str, max_token_parameter: str) -> None:
        self._model = model
        self._provider = provider
        self._model_name = model_name
        self._max_token_parameter = max_token_parameter

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        messages = [{"role": message.role, "content": message.content} for message in request.messages]
        parameters: dict[str, Any] = {}
        if request.temperature is not None:
            parameters["temperature"] = request.temperature
        if request.max_tokens is not None:
            parameters[self._max_token_parameter] = request.max_tokens

        try:
            result = await retry_async(
                lambda: self._model.ainvoke(messages, **parameters),
                operation_name="chat_generation",
                logger=logger,
            )
            content = result.content
            if isinstance(content, list):
                content = "".join(block.get("text", "") for block in content if isinstance(block, dict))
            if not isinstance(content, str) or not content.strip():
                logger.error(
                    "Chat provider returned an empty response",
                    extra={"provider": self._provider, "model": self._model_name},
                )
                raise ProviderError(f"{self._provider} returned an empty chat response")

            raw_usage = getattr(result, "usage_metadata", None) or {}
            usage = {
                key: int(value)
                for key, value in raw_usage.items()
                if key in {"input_tokens", "output_tokens", "total_tokens"} and value is not None
            }
            return GenerationResult(
                message=ChatMessage(role="assistant", content=content.strip()),
                provider=self._provider,
                model_name=request.model_name or self._model_name,
                usage=usage,
            )
        except ProviderError:
            raise
        except Exception as exc:
            logger.exception(
                "Chat provider generate failed",
                extra={"provider": self._provider, "model": self._model_name},
            )
            raise ProviderError(f"{self._provider} chat service is unavailable") from exc

    async def stream(self, request: GenerationRequest):
        """Yield generated text chunks from the underlying LangChain model."""
        messages = [{"role": message.role, "content": message.content} for message in request.messages]
        parameters: dict[str, Any] = {}
        if request.temperature is not None:
            parameters["temperature"] = request.temperature
        if request.max_tokens is not None:
            parameters[self._max_token_parameter] = request.max_tokens
        try:
            async for chunk in self._model.astream(messages, **parameters):
                content = chunk.content
                if isinstance(content, str) and content:
                    yield content
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and isinstance(block.get("text"), str):
                            yield block["text"]
        except Exception as exc:
            logger.exception(
                "Chat provider stream failed",
                extra={"provider": self._provider, "model": self._model_name},
            )
            raise ProviderError(f"{self._provider} chat streaming is unavailable") from exc
