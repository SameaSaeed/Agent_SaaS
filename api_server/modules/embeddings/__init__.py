"""Embedding strategy package built on top of LangChain.

This package implements the Strategy + Factory + Adapter + Registry design pattern
for selecting and running provider-specific embedding backends.
"""

from modules.embeddings.base import EmbeddingMetadata, EmbeddingProvider, EmbeddingStrategy
from modules.embeddings.factory import EmbeddingFactory
from modules.embeddings.registry import EmbeddingProviderRegistry, EmbeddingRegistry
from modules.embeddings.service import EmbeddingService

__all__ = [
    "EmbeddingFactory",
    "EmbeddingMetadata",
    "EmbeddingProvider",
    "EmbeddingProviderRegistry",
    "EmbeddingRegistry",
    "EmbeddingService",
    "EmbeddingStrategy",
]
