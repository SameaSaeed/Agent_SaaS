"""Retrieval reranker interface."""

from typing import Protocol

from modules.retrieval.base import RetrievedChunk


class Reranker(Protocol):
    """Rerank candidates against a query."""

    async def rerank(
        self,
        query: str,
        candidates: tuple[RetrievedChunk, ...],
        top_k: int,
    ) -> tuple[RetrievedChunk, ...]: ...
