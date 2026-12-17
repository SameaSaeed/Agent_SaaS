"""Embedding adapter for the vLLM-backed model API."""

from __future__ import annotations

import logging
import math
import re

import httpx

from modules.embeddings.base import EmbeddingMetadata, EmbeddingStrategy
from modules.embeddings.exceptions import ProviderConfigurationError
from shared.exceptions.exceptions import ProviderError
from shared.utils.retry import retry_async

logger = logging.getLogger(__name__)

# The /embed endpoint validates `text` with maxLength=8192 characters.
DEFAULT_MAX_INPUT_CHARS = 8192


class EmbeddingInputRejectedError(ProviderError):
    """The embedding server rejected the request body (HTTP 4xx)."""

    failure_code = "embedding_input_rejected"


class VLLMAPIEmbeddingAdapter(EmbeddingStrategy):
    """Generate document and query embeddings through POST /embed.

    Texts longer than ``max_input_chars`` are embedded in paragraph/line-aligned
    windows whose vectors are averaged and re-normalized, so long chunks are
    still represented in full instead of being rejected or truncated.
    """

    provider_name = "vllm"

    def __init__(
        self,
        model: str = "vllm-embedding",
        base_url: str = "https://utensil-dispersal-untracked.ngrok-free.dev",
        timeout: float = 300.0,
        dimensions: int = 768,
        max_input_chars: int = DEFAULT_MAX_INPUT_CHARS,
        **_: object,
    ) -> None:
        if max_input_chars < 1:
            raise ValueError("max_input_chars must be at least 1")
        self.model_name = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._dimensions = dimensions
        self._max_input_chars = max_input_chars

    @property
    def name(self) -> str:
        return self.provider_name

    @property
    def metadata(self) -> EmbeddingMetadata:
        return EmbeddingMetadata(
            provider=self.provider_name,
            model_name=self.model_name,
            dimensions=self._dimensions,
        )

    async def _embed(self, text: str, task: str) -> list[float]:
        """Embed one text, windowing it when it exceeds the server's input limit."""
        if len(text) <= self._max_input_chars:
            return await self._embed_once(text, task)
        windows = split_into_windows(text, self._max_input_chars)
        logger.info(
            "Embedding long text in windows",
            extra={"task": task, "text_chars": len(text), "window_count": len(windows)},
        )
        vectors = [await self._embed_once(window, task) for window in windows]
        return average_vectors(vectors, weights=[len(window) for window in windows])

    async def _embed_once(self, text: str, task: str) -> list[float]:
        async def call() -> list[float]:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/embed",
                    headers={"ngrok-skip-browser-warning": "true"},
                    json={"text": text, "task": task},
                )
                if 400 <= response.status_code < 500:
                    logger.error(
                        "vLLM embedding request was rejected",
                        extra={
                            "status_code": response.status_code,
                            "response_text": response.text[:500],
                            "task": task,
                            "text_chars": len(text),
                        },
                    )
                    raise EmbeddingInputRejectedError(
                        f"vLLM embedding request was rejected with HTTP {response.status_code}"
                    )
                response.raise_for_status()
                payload = response.json()
                vector = payload.get("embedding")
                if not isinstance(vector, list) or not vector:
                    raise ProviderConfigurationError("vLLM API returned an invalid embedding response")
                return [float(value) for value in vector]

        try:
            return await retry_async(
                call,
                operation_name="vllm_api_embedding",
                logger=logger,
                context={
                    "endpoint": f"{self._base_url}/embed",
                    "task": task,
                    "timeout_seconds": self._timeout,
                    "text_chars": len(text),
                },
            )
        except httpx.TransportError as exc:
            logger.error(
                "vLLM embedding provider became unreachable",
                extra={
                    "endpoint": f"{self._base_url}/embed",
                    "task": task,
                    "timeout_seconds": self._timeout,
                    "text_chars": len(text),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                },
                exc_info=True,
            )
            raise ProviderError("vLLM embedding service is unreachable") from exc

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for text in texts:
            embedding = await self._embed(text, "search_document")
            embeddings.append(embedding)
        return embeddings

    async def embed_query(self, text: str) -> list[float]:
        return await self._embed(text, "search_query")


def split_into_windows(text: str, max_chars: int) -> list[str]:
    """Split text into pieces of at most ``max_chars``, preferring paragraph, then line, then word breaks."""
    windows: list[str] = []
    remaining = text.strip()
    while len(remaining) > max_chars:
        cut = _best_break(remaining, max_chars)
        piece = remaining[:cut].strip()
        if piece:
            windows.append(piece)
        remaining = remaining[cut:].strip()
    if remaining:
        windows.append(remaining)
    return windows


def _best_break(text: str, max_chars: int) -> int:
    minimum = max_chars // 2
    for pattern in (r"\n\s*\n", r"\n", r"\s"):
        breaks = [match.end() for match in re.finditer(pattern, text[: max_chars + 1]) if minimum <= match.end() <= max_chars]
        if breaks:
            return breaks[-1]
    return max_chars


def average_vectors(vectors: list[list[float]], weights: list[int] | None = None) -> list[float]:
    """Weighted mean of equal-length vectors, L2-normalized."""
    if not vectors:
        raise ValueError("At least one vector is required")
    dimensions = len(vectors[0])
    if any(len(vector) != dimensions for vector in vectors):
        raise ProviderConfigurationError("vLLM API returned embeddings with inconsistent dimensions")
    weights = weights or [1] * len(vectors)
    total = float(sum(weights))
    mean = [sum(vector[i] * weight for vector, weight in zip(vectors, weights)) / total for i in range(dimensions)]
    norm = math.sqrt(sum(value * value for value in mean))
    return [value / norm for value in mean] if norm else mean
