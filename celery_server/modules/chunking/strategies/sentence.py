"""Sentence-aware chunking strategy."""

import re
from collections.abc import AsyncIterator

from modules.chunking.base import ChunkItem, ChunkingConfig, ChunkingStrategy


class SentenceChunker(ChunkingStrategy):
    """Split by sentence boundaries, then coalesce until the target size is reached."""

    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    async def chunk(self, text: str, config: ChunkingConfig | None = None) -> tuple[ChunkItem, ...]:
        return tuple([chunk async for chunk in self.stream(text, config)])

    async def stream(self, text: str, config: ChunkingConfig | None = None) -> AsyncIterator[ChunkItem]:
        cfg = config or ChunkingConfig()
        if not text:
            return

        current = ""
        cursor = 0
        index = 0
        for match in re.finditer(r"(?<=[.!?])\s+|\n+", text):
            sentence = text[cursor:match.start()].strip()
            cursor = match.end()
            if not sentence:
                continue
            candidate = f"{current} {sentence}".strip()
            if current and len(candidate) > (cfg.chunk_size or self.chunk_size):
                yield ChunkItem(index=index, text=current.strip(), metadata={**cfg.metadata, "strategy": "sentence"})
                index += 1
                current = sentence
            else:
                current = candidate
        remainder = text[cursor:].strip()
        if remainder:
            candidate = f"{current} {remainder}".strip()
            if current and len(candidate) > (cfg.chunk_size or self.chunk_size):
                yield ChunkItem(index=index, text=current.strip(), metadata={**cfg.metadata, "strategy": "sentence"})
                index += 1
                current = remainder
            else:
                current = candidate
        if current:
            yield ChunkItem(index=index, text=current.strip(), metadata={**cfg.metadata, "strategy": "sentence"})
