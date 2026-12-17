"""Hierarchical chunking strategy."""

from collections.abc import AsyncIterator

from modules.chunking.base import ChunkItem, ChunkingConfig, ChunkingStrategy
from modules.chunking.strategies.fixed import FixedChunker


class HierarchicalChunker(ChunkingStrategy):
    """Split into larger sections first, then recursively subdivide until size limit is met."""

    def __init__(self, chunk_size: int = 1200, overlap: int = 100, min_chunk_size: int = 200) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size

    async def chunk(self, text: str, config: ChunkingConfig | None = None) -> tuple[ChunkItem, ...]:
        return tuple([chunk async for chunk in self.stream(text, config)])

    async def stream(self, text: str, config: ChunkingConfig | None = None) -> AsyncIterator[ChunkItem]:
        cfg = config or ChunkingConfig()
        if not text:
            return
        start = 0
        index = 0
        chunk_size = cfg.chunk_size or self.chunk_size
        overlap = cfg.overlap or self.overlap
        max_chunk_size = cfg.max_chunk_size or self.chunk_size
        min_chunk_size = cfg.min_chunk_size or self.min_chunk_size
        while start < len(text):
            end = min(len(text), start + chunk_size)
            segment = text[start:end].strip()
            if segment:
                if len(segment) > max_chunk_size and len(segment) > min_chunk_size:
                    fixed = FixedChunker(chunk_size=chunk_size, overlap=overlap)
                    async for nested_chunk in fixed.stream(segment, cfg):
                        yield ChunkItem(index=index, text=nested_chunk.text, metadata={**cfg.metadata, "strategy": "hierarchical"})
                        index += 1
                else:
                    yield ChunkItem(index=index, text=segment, metadata={**cfg.metadata, "strategy": "hierarchical"})
                    index += 1
            if end >= len(text):
                break
            start = max(start + 1, end - overlap)
