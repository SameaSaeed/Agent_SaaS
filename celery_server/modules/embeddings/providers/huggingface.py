"""Hugging Face adapter built around the LangChain Hugging Face embeddings client."""

from __future__ import annotations

from typing import Any

from modules.embeddings.base import LangChainEmbeddingAdapter
from modules.embeddings.exceptions import ProviderConfigurationError

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:  # Optional until the Hugging Face embedding provider is selected.
    HuggingFaceEmbeddings = None


class HuggingFaceEmbeddingAdapter(LangChainEmbeddingAdapter):
    """Hugging Face embedding adapter."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", **kwargs: Any) -> None:
        super().__init__(
            provider_name="huggingface",
            model_name=model,
            backend_factory=self._build_backend,
            **kwargs,
        )

    def _build_backend(self) -> Any:
        if HuggingFaceEmbeddings is None:
            raise ProviderConfigurationError("Install the LangChain Hugging Face integration with: pip install langchain-huggingface")
        return HuggingFaceEmbeddings(model_name=self.model_name, **self._config)
