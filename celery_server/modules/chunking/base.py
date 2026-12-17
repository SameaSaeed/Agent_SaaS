"""Base interfaces for chunking strategies and pipeline usage."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import AsyncIterator
from typing import Any, Protocol


@dataclass(frozen=True)
class ChunkingConfig:
    """Chunking configuration values shared across strategies."""

    strategy: str = "fixed"
    chunk_size: int = 1000
    overlap: int = 0
    min_chunk_size: int = 200
    max_chunk_size: int = 1000
    breakpoint_percentile: float = 95.0
    separator: str = "\n\n"
    keep_separator: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Normalize omitted values from API requests and older persisted jobs."""
        strategy = (self.strategy or "fixed").lower()
        chunk_size = self.chunk_size
        if chunk_size is None:
            chunk_size = 500 if strategy == "recursive" else 1000
            object.__setattr__(self, "chunk_size", chunk_size)
        if self.overlap is None:
            overlap = 200 if strategy == "recursive" else 0
            object.__setattr__(self, "overlap", overlap)
        if self.min_chunk_size is None:
            object.__setattr__(self, "min_chunk_size", 200)
        if self.max_chunk_size is None:
            object.__setattr__(self, "max_chunk_size", 1000)
        if self.breakpoint_percentile is None:
            object.__setattr__(self, "breakpoint_percentile", 95.0)


@dataclass(frozen=True)
class ChunkItem:
    """A single chunk with metadata."""

    index: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content(self) -> str:
        """Compatibility property for code that used the legacy TextChunk representation."""
        return self.text


@dataclass(frozen=True)
class ChunkingResult:
    """Output encapsulation for a chunking run."""

    chunks: tuple[ChunkItem, ...]
    strategy: str
    metadata: dict[str, Any] = field(default_factory=dict)


TextChunk = ChunkItem


class ChunkingStrategy(Protocol):
    """Split text into normalized chunk objects."""

    async def chunk(self, text: str, config: ChunkingConfig | None = None) -> tuple[ChunkItem, ...]: ...

    def stream(self, text: str, config: ChunkingConfig | None = None) -> AsyncIterator[ChunkItem]: ...


class BoundarySelector(Protocol):
    """Optional strategy hook used by semantic or agentic chunkers."""

    async def select_boundaries(self, sentences: list[str]) -> list[int]: ...
