"""Data model for processed document output."""

from dataclasses import dataclass, field

from modules.chunking.base import ChunkItem


@dataclass(frozen=True)
class ExtractedDocument:
    """Normalized document output for downstream consumers."""

    filename: str
    content: str
    storage_key: str | None = None
    chunks: tuple[ChunkItem, ...] = field(default_factory=tuple)
