"""Ollama adapter built around the LangChain Ollama embeddings client."""

from __future__ import annotations

from typing import Any

from modules.embeddings.base import LangChainEmbeddingAdapter
from modules.embeddings.exceptions import ProviderConfigurationError

try:
    from langchain_ollama import OllamaEmbeddings
except ImportError:
    try:
        from langchain_community.embeddings import OllamaEmbeddings
    except ImportError:  # Optional until Ollama embeddings are selected.
        OllamaEmbeddings = None


class OllamaEmbeddingAdapter(LangChainEmbeddingAdapter):
    """Ollama embedding adapter."""

    def __init__(self, model: str = "nomic-embed-text", base_url: str | None = None, **kwargs: Any) -> None:
        super().__init__(
            provider_name="ollama",
            model_name=model,
            backend_factory=self._build_backend,
            base_url=base_url,
            **kwargs,
        )

    def _build_backend(self) -> Any:
        if OllamaEmbeddings is None:
            raise ProviderConfigurationError("Install the LangChain Ollama integration with: pip install langchain-ollama")
        config = {key: value for key, value in self._config.items() if key != "base_url"}
        return OllamaEmbeddings(model=self.model_name, base_url=self._config.get("base_url"), **config)
