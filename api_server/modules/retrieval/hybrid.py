"""Hybrid retrieval: dense semantic search plus BM25 keyword search, fused with RRF."""

from typing import Protocol

from modules.embeddings.base import EmbeddingProvider
from modules.retrieval.base import RetrievedChunk
from shared.schemas.models import TenantContext


class HybridSearchStore(Protocol):
    """Vector store capable of fused dense + sparse search."""

    async def hybrid_search(
        self,
        context: TenantContext,
        chatbot_id: str,
        vector: list[float],
        query_text: str,
        top_k: int,
        *,
        prefetch_limit: int,
    ) -> tuple[RetrievedChunk, ...]: ...


class HybridRetriever:
    """Combine semantic and keyword retrieval results for one chatbot."""

    def __init__(
        self,
        embeddings: EmbeddingProvider,
        vector_store: HybridSearchStore,
        *,
        prefetch_limit: int = 30,
    ) -> None:
        if prefetch_limit < 1:
            raise ValueError("prefetch_limit must be at least 1")
        self._embeddings = embeddings
        self._vector_store = vector_store
        self._prefetch_limit = prefetch_limit

    async def retrieve(
        self,
        context: TenantContext,
        chatbot_id: str,
        query: str,
        top_k: int,
    ) -> tuple[RetrievedChunk, ...]:
        """Return the top_k fused chunks; each search arm fetches prefetch_limit candidates."""
        query_vector = await self._embeddings.embed_query(query)
        return await self._vector_store.hybrid_search(
            context,
            chatbot_id,
            query_vector,
            query,
            top_k,
            prefetch_limit=max(self._prefetch_limit, top_k),
        )
