"""Factory for constructing embedding providers."""

from __future__ import annotations

from typing import Any

from modules.embeddings.providers import (
    CohereEmbeddingAdapter,
    HuggingFaceEmbeddingAdapter,
    VLLMAPIEmbeddingAdapter,
    OllamaEmbeddingAdapter,
    OpenAIEmbeddingAdapter,
    VoyageEmbeddingAdapter,
)
from modules.embeddings.registry import EmbeddingRegistry


_DEFAULT_PROVIDERS = {
    "vllm": VLLMAPIEmbeddingAdapter,
    "openai": OpenAIEmbeddingAdapter,
    "huggingface": HuggingFaceEmbeddingAdapter,
    "cohere": CohereEmbeddingAdapter,
    "voyage": VoyageEmbeddingAdapter,
    "ollama": OllamaEmbeddingAdapter,
}


class EmbeddingFactory:
    """Build provider instances by name using the registry."""

    _registry = EmbeddingRegistry()

    @classmethod
    def register(cls, provider_name: str, factory: Any) -> None:
        cls._registry.register(provider_name, factory)

    @classmethod
    def create(cls, provider_name: str, **kwargs: Any) -> Any:
        factory = cls._registry.get(provider_name)
        return factory(**kwargs)

    @classmethod
    def list(cls) -> list[str]:
        return cls._registry.list()


for _name, _provider_factory in _DEFAULT_PROVIDERS.items():
    EmbeddingFactory.register(_name, _provider_factory)
