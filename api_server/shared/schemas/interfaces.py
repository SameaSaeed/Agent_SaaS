"""Core interfaces used throughout the architecture."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class StorageProvider(Protocol):
    """Abstract storage adapter for persisted content."""

    async def upload(self, key: str, content: bytes, *, metadata: dict[str, Any] | None = None) -> str: ...
    async def download(self, key: str) -> bytes: ...
    async def delete(self, key: str) -> None: ...


@runtime_checkable
class DocumentExtractor(Protocol):
    """Extract text from a document blob."""

    async def extract(self, filename: str, content: bytes) -> str: ...


@runtime_checkable
class ChunkingStrategy(Protocol):
    """Strategy interface for chunking text into blocks."""

    async def chunk(self, text: str, config: Any | None = None) -> tuple[Any, ...]: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Strategy interface for converting text into vectors."""

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class VectorStoreProvider(Protocol):
    """Interface for vector persistence and search."""

    async def upsert(self, *, collection: str, items: list[dict[str, Any]]) -> tuple[str, ...]: ...
    async def search(self, *, collection: str, query_vector: list[float], top_k: int = 5) -> tuple[Any, ...]: ...


@runtime_checkable
class RetrievalProvider(Protocol):
    """Provider used by retrieval orchestration."""

    async def retrieve(self, *, query: str, tenant_id: str, top_k: int = 5) -> tuple[Any, ...]: ...


@runtime_checkable
class MemoryProvider(Protocol):
    """Conversation or agent memory provider."""

    async def get(self, *, key: str, tenant_id: str) -> Any: ...
    async def set(self, *, key: str, tenant_id: str, value: Any) -> None: ...

