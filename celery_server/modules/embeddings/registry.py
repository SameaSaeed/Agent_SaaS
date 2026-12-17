"""Registry pattern for embedding providers."""

from __future__ import annotations

from typing import Any, Callable

from modules.embeddings.exceptions import UnsupportedProviderError
from modules.embeddings.providers import (
    CohereEmbeddingAdapter,
    HuggingFaceEmbeddingAdapter,
    VLLMAPIEmbeddingAdapter,
    OllamaEmbeddingAdapter,
    OpenAIEmbeddingAdapter,
    VoyageEmbeddingAdapter,
)


class EmbeddingRegistry:
    """Keep a mapping of provider names to provider factory callables."""

    def __init__(self) -> None:
        self._providers: dict[str, Callable[..., Any]] = {}
        self._register_default_providers()

    def default(self, provider_name: str = "ollama", **kwargs: Any) -> Any:
        return self.get(provider_name)(**kwargs)

    def _register_default_providers(self) -> None:
        for provider_name, factory in {
            "vllm": VLLMAPIEmbeddingAdapter,
            "openai": OpenAIEmbeddingAdapter,
            "huggingface": HuggingFaceEmbeddingAdapter,
            "cohere": CohereEmbeddingAdapter,
            "voyage": VoyageEmbeddingAdapter,
            "ollama": OllamaEmbeddingAdapter,
        }.items():
            self.register(provider_name, factory)

    def register(self, provider_name: str, factory: Callable[..., Any]) -> None:
        self._providers[provider_name.lower()] = factory

    def unregister(self, provider_name: str) -> None:
        self._providers.pop(provider_name.lower(), None)

    def get(self, provider_name: str) -> Callable[..., Any]:
        if provider_name is None:
            raise UnsupportedProviderError("A provider name is required.")
        factory = self._providers.get(provider_name.lower())
        if factory is None:
            available = ", ".join(sorted(self._providers))
            raise UnsupportedProviderError(f"Unsupported embedding provider: '{provider_name}'. Available: {available}")
        return factory

    def list(self) -> list[str]:
        return sorted(self._providers)

    def __contains__(self, provider_name: str) -> bool:
        return provider_name.lower() in self._providers


class EmbeddingProviderRegistry(EmbeddingRegistry):
    """Backward-compatible registry alias used by the application services."""

    def default(self, *, config: Any | None = None, provider_name: str | None = None, **kwargs: Any) -> Any:
        target_name = provider_name or ("ollama" if config is None else getattr(config, "EMBEDDING_PROVIDER", "ollama"))
        return self.get(target_name)(**kwargs)
