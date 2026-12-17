"""OpenAI adapter built around LangChain's OpenAI embeddings client."""

from __future__ import annotations

from typing import Any

from modules.embeddings.base import LangChainEmbeddingAdapter
from modules.embeddings.exceptions import ProviderConfigurationError

try:
    from langchain_openai import OpenAIEmbeddings
except ImportError:  # Optional until the OpenAI embedding provider is selected.
    OpenAIEmbeddings = None


class OpenAIEmbeddingAdapter(LangChainEmbeddingAdapter):
    """OpenAI embedding adapter."""

    def __init__(self, model: str = "text-embedding-3-small", api_key: str | None = None, **kwargs: Any) -> None:
        self._api_key = api_key
        super().__init__(
            provider_name="openai",
            model_name=model,
            backend_factory=self._build_backend,
            api_key=api_key,
            **kwargs,
        )

    def _build_backend(self) -> Any:
        if OpenAIEmbeddings is None:
            raise ProviderConfigurationError("Install the LangChain OpenAI integration with: pip install langchain-openai")
        return OpenAIEmbeddings(model=self.model_name, api_key=self._api_key, **self._config)
