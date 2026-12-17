"""Compatibility pipeline bridging training code to canonical chunking."""

from collections.abc import AsyncIterator
from typing import Any

from modules.chunking.base import ChunkItem, ChunkingConfig
from modules.chunking.factory import ChunkingFactory


class ChunkingPipeline:
    def __init__(
        self,
        *,
        embeddings: Any | None = None,
        agentic_selector: Any | None = None,
        factory: type[ChunkingFactory] = ChunkingFactory,
    ) -> None:
        self._embeddings = embeddings
        self._agentic_selector = agentic_selector
        self._factory = factory

    async def run(
        self,
        text: str,
        metadata: dict[str, Any],
        *,
        strategy: ChunkingConfig,
    ) -> tuple[ChunkItem, ...]:
        return tuple([chunk async for chunk in self.stream(text, metadata, strategy=strategy)])

    async def stream(
        self,
        text: str,
        metadata: dict[str, Any],
        *,
        strategy: ChunkingConfig,
    ) -> AsyncIterator[ChunkItem]:
        """Yield finalized chunks as soon as the selected strategy can produce them."""
        config = ChunkingConfig(
            strategy=strategy.strategy,
            chunk_size=strategy.chunk_size,
            overlap=strategy.overlap,
            min_chunk_size=strategy.min_chunk_size,
            max_chunk_size=strategy.max_chunk_size,
            breakpoint_percentile=strategy.breakpoint_percentile,
            separator=strategy.separator,
            keep_separator=strategy.keep_separator,
            metadata=metadata,
        )
        normalized_text = text.strip()
        if not normalized_text:
            return
        # A document no longer than one chunk is always exactly one chunk.
        short_document_limit = {
            "semantic": config.min_chunk_size,
            "agentic": config.max_chunk_size,
        }.get(config.strategy, config.chunk_size)
        # Markdown sizes are tokens and its chunks carry heading metadata, so it always runs the chunker.
        if config.strategy != "markdown" and normalized_text and len(normalized_text) <= (short_document_limit or 0):
            yield ChunkItem(
                index=0,
                text=normalized_text,
                metadata={**metadata, "strategy": config.strategy, "single_chunk": True},
            )
            return

        chunker = self._factory.create(
            config,
            embeddings=self._embeddings,
            selector=self._agentic_selector,
        )
        stream = getattr(chunker, "stream", None)
        source = stream(text, config) if stream is not None else _iterate(await chunker.chunk(text, config))
        if config.strategy not in _SELF_SIZED_STRATEGIES:
            limit = max(config.chunk_size or 0, config.max_chunk_size or 0) + (config.min_chunk_size or 0)
            source = merge_undersized(source, minimum=config.min_chunk_size or 0, limit=limit, overlap=config.overlap or 0)
        async for chunk in source:
            yield chunk


# Markdown (token-based) and semantic chunking enforce minimum sizes themselves.
_SELF_SIZED_STRATEGIES = {"markdown", "semantic"}


async def _iterate(chunks: tuple[ChunkItem, ...]) -> AsyncIterator[ChunkItem]:
    for chunk in chunks:
        yield chunk


async def merge_undersized(
    chunks: AsyncIterator[ChunkItem],
    *,
    minimum: int,
    limit: int,
    overlap: int = 0,
) -> AsyncIterator[ChunkItem]:
    """Join any chunk shorter than ``minimum`` characters with its neighbour.

    Empty chunks are dropped, a merge never exceeds ``limit`` characters, text
    repeated as overlap between the two chunks is not duplicated, and indexes
    are renumbered so they stay contiguous.
    """
    pending: ChunkItem | None = None
    index = 0
    async for chunk in chunks:
        if not chunk.text.strip():
            continue
        if pending is None:
            pending = chunk
            continue
        small = len(pending.text) < minimum or len(chunk.text) < minimum
        joined = _join_without_overlap(pending.text, chunk.text, overlap)
        if small and len(joined) <= limit:
            pending = ChunkItem(index=pending.index, text=joined, metadata=_merged_metadata(pending, chunk))
            continue
        yield ChunkItem(index=index, text=pending.text, metadata=pending.metadata)
        index += 1
        pending = chunk
    if pending is not None:
        yield ChunkItem(index=index, text=pending.text, metadata=pending.metadata)


def _join_without_overlap(first: str, second: str, overlap: int) -> str:
    """Concatenate, dropping the longest prefix of ``second`` that already ends ``first``.

    Only matches of a meaningful length count, so a coincidental shared
    character is never mistaken for overlap.
    """
    if overlap <= 0:
        return f"{first}\n\n{second}"
    longest = min(len(first), len(second), overlap + 64)
    shortest = min(20, overlap)
    for size in range(longest, shortest - 1, -1):
        if first.endswith(second[:size]):
            remainder = second[size:].lstrip()
            return f"{first}\n\n{remainder}" if remainder else first
    return f"{first}\n\n{second}"


def _merged_metadata(first: ChunkItem, second: ChunkItem) -> dict[str, Any]:
    metadata = {**first.metadata, "merged_chunks": int(first.metadata.get("merged_chunks", 1)) + 1}
    if "end" in second.metadata:
        metadata["end"] = second.metadata["end"]
    return metadata
