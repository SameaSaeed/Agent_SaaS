"""Base interfaces and adapters for embedding strategies."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable

from modules.embeddings.exceptions import ProviderConfigurationError
from shared.utils.retry import retry_async

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EmbeddingMetadata:
    """Identity metadata for an embedding backend."""

    provider: str
    model_name: str
    dimensions: int | None = None


class EmbeddingStrategy(ABC):
    """Strategy interface used by the application to embed text."""

    provider_name: str
    model_name: str

    @property
    @abstractmethod
    def metadata(self) -> EmbeddingMetadata:
        """Return the model metadata after initialization."""

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of documents."""

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a single query."""


EmbeddingProvider = EmbeddingStrategy


class LangChainEmbeddingAdapter(EmbeddingStrategy):
    """Adapter that wraps a LangChain embedding backend behind a stable interface."""

    def __init__(
        self,
        provider_name: str,
        model_name: str,
        backend_factory: Callable[[], Any],
        **kwargs: Any,
    ) -> None:
        self.provider_name = provider_name
        self.model_name = model_name
        self._backend_factory = backend_factory
        self._config = kwargs
        self._backend: Any | None = None

    @property
    def name(self) -> str:
        return self.provider_name

    @property
    def metadata(self) -> EmbeddingMetadata:
        return EmbeddingMetadata(
            provider=self.provider_name,
            model_name=self.model_name,
            dimensions=self._config.get("dimensions"),
        )

    def _ensure_backend(self) -> Any:
        if self._backend is None:
            try:
                self._backend = self._backend_factory()
            except Exception as exc:  # pragma: no cover - imported in environment-specific runtime
                logger.exception(
                    "Failed to initialize embedding backend",
                    extra={"provider": self.provider_name, "model": self.model_name},
                )
                raise ProviderConfigurationError(
                    f"Failed to initialize the '{self.provider_name}' embedding backend."
                ) from exc
        return self._backend

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            backend = self._ensure_backend()
            if hasattr(backend, "aembed_documents"):
                vectors = await retry_async(
                    lambda: backend.aembed_documents(texts),
                    operation_name="embedding_documents",
                    logger=logger,
                )
            else:
                vectors = backend.embed_documents(texts)
            return [list(map(float, vector)) for vector in vectors]
        except ProviderConfigurationError:
            raise
        except Exception:
            logger.exception(
                "Document embedding failed",
                extra={"provider": self.provider_name, "model": self.model_name, "text_count": len(texts)},
            )
            raise

    async def embed_query(self, text: str) -> list[float]:
        try:
            backend = self._ensure_backend()
            if hasattr(backend, "aembed_query"):
                vector = await retry_async(
                    lambda: backend.aembed_query(text),
                    operation_name="embedding_query",
                    logger=logger,
                )
            else:
                vector = backend.embed_query(text)
            return list(map(float, vector))
        except ProviderConfigurationError:
            raise
        except Exception:
            logger.exception(
                "Query embedding failed",
                extra={"provider": self.provider_name, "model": self.model_name},
            )
            raise
