"""Service layer for embedding generation."""

from __future__ import annotations

from typing import Any

from modules.embeddings.factory import EmbeddingFactory
from modules.embeddings.registry import EmbeddingRegistry


class EmbeddingService:
    """High-level orchestrator for embedding providers."""

    def __init__(self, provider_name: str = "ollama", registry: EmbeddingRegistry | None = None, **kwargs: Any) -> None:
        self.registry = registry or EmbeddingRegistry()
        self.provider_name = provider_name
        self.kwargs = kwargs
        self._provider = EmbeddingFactory.create(provider_name, **kwargs)

    @property
    def provider(self) -> Any:
        return self._provider

    async def embed_documents(self, texts: list[str], provider_name: str | None = None) -> list[list[float]]:
        provider = self._provider if provider_name is None else EmbeddingFactory.create(provider_name, **self.kwargs)
        return await provider.embed_documents(texts)

    async def embed_query(self, text: str, provider_name: str | None = None) -> list[float]:
        provider = self._provider if provider_name is None else EmbeddingFactory.create(provider_name, **self.kwargs)
        return await provider.embed_query(text)
