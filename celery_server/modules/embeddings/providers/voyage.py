"""Voyage adapter built around the LangChain Voyage embeddings client."""

from __future__ import annotations

from typing import Any

from modules.embeddings.base import LangChainEmbeddingAdapter
from modules.embeddings.exceptions import ProviderConfigurationError

try:
    from langchain_voyageai import VoyageAIEmbeddings
except ImportError:  # Optional until Voyage embeddings are selected.
    VoyageAIEmbeddings = None


class VoyageEmbeddingAdapter(LangChainEmbeddingAdapter):
    """Voyage AI embedding adapter."""

    def __init__(self, model: str = "voyage-3", api_key: str | None = None, **kwargs: Any) -> None:
        super().__init__(
            provider_name="voyage",
            model_name=model,
            backend_factory=self._build_backend,
            api_key=api_key,
            **kwargs,
        )

    def _build_backend(self) -> Any:
        if VoyageAIEmbeddings is None:
            raise ProviderConfigurationError("Install the Voyage AI integration with: pip install langchain-voyageai")
        return VoyageAIEmbeddings(model=self.model_name, voyage_api_key=self._config.get("api_key"), **self._config)
