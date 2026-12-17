"""Recursive chunking strategy."""

from collections.abc import AsyncIterator

from modules.chunking.base import ChunkItem, ChunkingConfig, ChunkingStrategy


class RecursiveChunker(ChunkingStrategy):
    """Prefer paragraph and sentence boundaries before falling back to size-based splitting."""

    def __init__(self, chunk_size: int = 500, overlap: int = 100) -> None:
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

        # Treat chunk_size as the maximum, and only accept natural breaks that
        # produce a substantial chunk. This prevents short Markdown lines or
        # paragraphs near the start of a window from creating tiny chunks.
        minimum_size = min(max(1, cfg.min_chunk_size), max(1, chunk_size // 2))
        start = 0
        index = 0
        while start < len(text):
            target_end = min(len(text), start + chunk_size)
            if target_end == len(text):
                end = len(text)
            else:
                # Reserve enough room for the final chunk. Overlap is included
                # in the next chunk, so account for it when avoiding a tiny tail.
                max_end = min(target_end, len(text) - minimum_size + overlap)
                lower_end = min(start + minimum_size, max_end)
                end = _preferred_boundary(text, start, lower_end, max_end) or max_end

            segment = text[start:end].strip()
            if segment:
                yield ChunkItem(index=index, text=segment, metadata={**cfg.metadata, "start": start, "end": end})
                index += 1
            if end >= len(text):
                break

            next_start = end - overlap
            if next_start <= start:
                next_start = end
            start = next_start

    async def split(self, text: str, metadata: dict | None = None) -> tuple[ChunkItem, ...]:
        return await self.chunk(text, ChunkingConfig(chunk_size=self.chunk_size, overlap=self.overlap, metadata=metadata or {}))


def _preferred_boundary(text: str, start: int, lower_end: int, upper_end: int) -> int | None:
    """Return the latest paragraph, line, or sentence boundary in the allowed range."""
    boundaries: list[int] = []
    for separator in ("\n\n", "\n", ". "):
        position = text.rfind(separator, start, upper_end)
        if position >= 0:
            boundary = position + len(separator)
            if lower_end <= boundary <= upper_end:
                boundaries.append(boundary)
    return max(boundaries) if boundaries else None
