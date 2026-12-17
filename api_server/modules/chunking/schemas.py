"""Input and output schemas for chunking API usage."""

from dataclasses import dataclass, field
from typing import Any

from modules.chunking.base import ChunkingResult


@dataclass(frozen=True)
class ChunkingRequest:
    """Request payload for one chunking job."""

    strategy: str = "fixed"
    text: str = ""
    chunk_size: int = 1000
    overlap: int = 0
    min_chunk_size: int = 200
    max_chunk_size: int = 1000
    breakpoint_percentile: float = 95.0
    metadata: dict[str, Any] = field(default_factory=dict)


ChunkingOutput = ChunkingResult
