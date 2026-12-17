"""Legacy embedding provider and selector compatibility shims."""

from __future__ import annotations

from typing import Any

from modules.embeddings.providers.ollama import OllamaEmbeddingAdapter


class OllamaEmbeddingProvider(OllamaEmbeddingAdapter):
    """Compatibility wrapper for the older embedding provider API."""

    def __init__(self, config: Any | None = None, **kwargs: Any) -> None:
        base_url = getattr(config, "OLLAMA_BASE_URL", None) if config is not None else kwargs.get("base_url")
        model = getattr(config, "OLLAMA_EMBEDDING_MODEL", "nomic-embed-text") if config is not None else kwargs.get("model", "nomic-embed-text")
        super().__init__(model=model, base_url=base_url, **kwargs)


class OllamaAgenticBoundarySelector:
    """Compatibility selector used by the older training pipeline."""

    def __init__(self, config: Any | None = None) -> None:
        self._config = config

    async def select_boundaries(self, sentences: list[str]) -> list[int]:
        if len(sentences) < 2:
            return []
        return [max(1, min(len(sentences) - 1, len(sentences) // 2))]
