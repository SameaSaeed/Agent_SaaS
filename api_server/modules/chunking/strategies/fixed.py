"""Fixed-size chunking strategy."""

from collections.abc import AsyncIterator

from modules.chunking.base import ChunkItem, ChunkingConfig, ChunkingStrategy


class FixedChunker(ChunkingStrategy):
    """Split text into fixed-size windows with a simple overlap."""

    def __init__(self, chunk_size: int = 1000, overlap: int = 0) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    async def chunk(self, text: str, config: ChunkingConfig | None = None) -> tuple[ChunkItem, ...]:
        return tuple([chunk async for chunk in self.stream(text, config)])

    async def stream(self, text: str, config: ChunkingConfig | None = None) -> AsyncIterator[ChunkItem]:
        cfg = config or ChunkingConfig()
        chunk_size = cfg.chunk_size if cfg.chunk_size > 0 else self.chunk_size
        overlap = cfg.overlap if cfg.overlap >= 0 else self.overlap
        if not text:
            return

        start = 0
        index = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            segment = text[start:end].strip()
            if segment:
                yield ChunkItem(index=index, text=segment, metadata={**cfg.metadata, "start": start, "end": end})
                index += 1
            if end >= len(text):
                break
            start = max(start + 1, end - overlap)

    async def split(self, text: str, metadata: dict | None = None) -> tuple[ChunkItem, ...]:
        return await self.chunk(text, ChunkingConfig(chunk_size=self.chunk_size, overlap=self.overlap, metadata=metadata or {}))
