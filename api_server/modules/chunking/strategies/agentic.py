"""Agentic chunking strategy using a boundary selector."""

import re
from collections.abc import AsyncIterator

from modules.chunking.base import ChunkItem, ChunkingConfig, ChunkingStrategy


class AgenticChunker(ChunkingStrategy):
    """Use a provider-selectable boundary index list to split text."""

    def __init__(self, selector: object | None = None, *, min_chunk_size: int = 200, max_chunk_size: int = 1000) -> None:
        self.selector = selector
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

    async def chunk(self, text: str, config: ChunkingConfig | None = None) -> tuple[ChunkItem, ...]:
        return tuple([chunk async for chunk in self.stream(text, config)])

    async def stream(self, text: str, config: ChunkingConfig | None = None) -> AsyncIterator[ChunkItem]:
        cfg = config or ChunkingConfig()
        if not text:
            return
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]
        if not sentences:
            return

        boundaries: list[int] = []
        if self.selector is not None and hasattr(self.selector, "select_boundaries"):
            boundaries = await self.selector.select_boundaries(sentences)
        boundaries = [boundary for boundary in boundaries if 0 < boundary < len(sentences)]

        current = ""
        chunk_index = 0
        for index, sentence in enumerate(sentences):
            if current and (index in boundaries or len(f"{current} {sentence}".strip()) > (cfg.max_chunk_size or self.max_chunk_size)):
                yield ChunkItem(index=chunk_index, text=current.strip(), metadata={**cfg.metadata, "strategy": "agentic"})
                chunk_index += 1
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            yield ChunkItem(index=chunk_index, text=current.strip(), metadata={**cfg.metadata, "strategy": "agentic"})

    async def split(self, text: str, metadata: dict | None = None) -> tuple[ChunkItem, ...]:
        return await self.chunk(text, ChunkingConfig(min_chunk_size=self.min_chunk_size, max_chunk_size=self.max_chunk_size, metadata=metadata or {}))
