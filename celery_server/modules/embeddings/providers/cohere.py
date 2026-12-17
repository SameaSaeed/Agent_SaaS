"""Cohere adapter built around the LangChain Cohere embeddings client."""

from __future__ import annotations

from typing import Any

from modules.embeddings.base import LangChainEmbeddingAdapter
from modules.embeddings.exceptions import ProviderConfigurationError

try:
    from langchain_cohere import CohereEmbeddings
except ImportError:  # Optional until Cohere embeddings are selected.
    CohereEmbeddings = None


class CohereEmbeddingAdapter(LangChainEmbeddingAdapter):
    """Cohere embedding adapter."""

    def __init__(self, model: str = "embed-english-v3.0", api_key: str | None = None, **kwargs: Any) -> None:
        super().__init__(
            provider_name="cohere",
            model_name=model,
            backend_factory=self._build_backend,
            api_key=api_key,
            **kwargs,
        )

    def _build_backend(self) -> Any:
        if CohereEmbeddings is None:
            raise ProviderConfigurationError("Install the LangChain Cohere integration with: pip install langchain-cohere")
        return CohereEmbeddings(model=self.model_name, cohere_api_key=self._config.get("api_key"), **self._config)
