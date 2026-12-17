"""Markdown-aware chunking strategy backed by the structure-aware token chunker."""

import asyncio
import re
from collections.abc import AsyncIterator

from modules.chunking.base import ChunkItem, ChunkingConfig, ChunkingStrategy
from modules.chunking.markdown import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MIN_TOKENS,
    DEFAULT_OVERLAP_TOKENS,
    DEFAULT_TARGET_TOKENS,
    MarkdownChunker,
    MarkdownChunkingOptions,
    TokenCounter,
)
from shared.config.config import settings


class MarkdownAwareChunker(ChunkingStrategy):
    """Split Markdown by heading hierarchy with token-based sizes.

    ``chunk_size`` is the target and ``max_chunk_size`` the hard ceiling, both
    in tokens; ``overlap`` is repeated prose between pieces of a split section;
    sections under ``min_chunk_size`` tokens merge with related siblings.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        overlap: int | None = None,
        *,
        max_chunk_size: int | None = None,
        min_chunk_size: int | None = None,
        encoding: str | None = None,
        counter: TokenCounter | None = None,
    ) -> None:
        self.options = MarkdownChunkingOptions(
            target_tokens=chunk_size if chunk_size is not None else DEFAULT_TARGET_TOKENS,
            max_tokens=max_chunk_size if max_chunk_size is not None else DEFAULT_MAX_TOKENS,
            overlap_tokens=overlap if overlap is not None else DEFAULT_OVERLAP_TOKENS,
            min_tokens=min_chunk_size if min_chunk_size is not None else DEFAULT_MIN_TOKENS,
            encoding=encoding or settings.CHUNK_TOKENIZER_ENCODING,
        )
        self._chunker = MarkdownChunker(self.options, counter)

    async def chunk(self, text: str, config: ChunkingConfig | None = None) -> tuple[ChunkItem, ...]:
        return tuple([chunk async for chunk in self.stream(text, config)])

    async def stream(self, text: str, config: ChunkingConfig | None = None) -> AsyncIterator[ChunkItem]:
        base_metadata = (config.metadata if config else None) or {}
        chunks = await asyncio.to_thread(self._chunker.chunk, text or "")
        for index, chunk in enumerate(chunks):
            heading_path = [_plain(title) for title in chunk.heading_path]
            yield ChunkItem(
                index=index,
                text=chunk.text,
                metadata={
                    **base_metadata,
                    "strategy": "markdown",
                    "heading_path": heading_path,
                    "section_title": heading_path[-1] if heading_path else "",
                    "chunk_type": chunk.chunk_type,
                    "token_count": chunk.token_count,
                    "overlap_tokens": chunk.overlap_tokens,
                    "tokenizer": self._chunker.counter.name,
                },
            )


_INLINE_MARKUP = re.compile(r"<[^>]+>|[*_`]+")


def _plain(title: str) -> str:
    """Heading text without inline Markdown/HTML markup, for metadata and citations."""
    return " ".join(_INLINE_MARKUP.sub("", title).split())
