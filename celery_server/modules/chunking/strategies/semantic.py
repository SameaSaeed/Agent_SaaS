"""Semantic chunking strategy."""

import logging
import math
from collections.abc import AsyncIterator

from modules.chunking.base import ChunkItem, ChunkingConfig, ChunkingStrategy
from modules.chunking.strategies.recursive import RecursiveChunker

ANALYSIS_CHUNK_SIZE = 2000
ANALYSIS_OVERLAP = 500


class SemanticChunker(ChunkingStrategy):
    """Find semantic boundaries between overlapping recursive text windows."""

    def __init__(
        self,
        embeddings: object | None = None,
        *,
        min_chunk_size: int = 1500,
        max_chunk_size: int = 10000,
        breakpoint_percentile: float = 95.0,
    ) -> None:
        if min_chunk_size * 2 > max_chunk_size:
            raise ValueError("max_chunk_size must be large enough to keep both chunks above min_chunk_size")
        self.embeddings = embeddings
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.breakpoint_percentile = breakpoint_percentile

    async def chunk(self, text: str, config: ChunkingConfig | None = None) -> tuple[ChunkItem, ...]:
        return tuple([chunk async for chunk in self.stream(text, config)])

    async def stream(self, text: str, config: ChunkingConfig | None = None) -> AsyncIterator[ChunkItem]:
        cfg = config or ChunkingConfig()
        if not text:
            return
        analysis_config = ChunkingConfig(
            strategy="recursive",
            chunk_size=ANALYSIS_CHUNK_SIZE,
            overlap=ANALYSIS_OVERLAP,
            metadata=cfg.metadata,
        )
        analysis_chunks = await RecursiveChunker(
            chunk_size=ANALYSIS_CHUNK_SIZE,
            overlap=ANALYSIS_OVERLAP,
        ).chunk(text, analysis_config)

        logger = logging.getLogger(__name__)
        logger.info(
            "Semantic chunk analysis started",
            extra={
                "text_chars": len(text),
                "analysis_chunk_count": len(analysis_chunks),
                "analysis_chunk_size": ANALYSIS_CHUNK_SIZE,
                "analysis_overlap": ANALYSIS_OVERLAP,
                "minimum_chunk_size": self.min_chunk_size,
                "maximum_chunk_size": self.max_chunk_size,
            },
        )

        semantic_boundaries: list[int] = []
        if self.embeddings is not None and len(analysis_chunks) > 1:
            embeddings = []
            for analysis_index, analysis_chunk in enumerate(analysis_chunks, start=1):
                logger.info(
                    "Semantic analysis window embedding",
                    extra={
                        "analysis_index": analysis_index,
                        "analysis_chunk_count": len(analysis_chunks),
                        "analysis_char_count": len(analysis_chunk.text),
                    },
                )
                window_embeddings = await self.embeddings.embed_documents([analysis_chunk.text])
                if len(window_embeddings) != 1:
                    raise ValueError("Embedding provider returned an invalid semantic analysis vector count")
                embeddings.append(window_embeddings[0])

            diffs = [1.0 - cosine(left, right) for left, right in zip(embeddings, embeddings[1:])]
            threshold = percentile(
                diffs,
                self.breakpoint_percentile if self.breakpoint_percentile else cfg.breakpoint_percentile,
            )
            for left_chunk, right_chunk, diff in zip(analysis_chunks, analysis_chunks[1:], diffs):
                if diff >= threshold:
                    # The analysis chunks overlap; place a candidate boundary in
                    # the middle of that overlap to avoid dropping source text.
                    left_end = int(left_chunk.metadata["end"])
                    right_start = int(right_chunk.metadata["start"])
                    semantic_boundaries.append((left_end + right_start) // 2)

        bounded = _fit_chunk_sizes(text, semantic_boundaries, self.min_chunk_size, self.max_chunk_size)
        logger.info(
            "Semantic chunk analysis completed",
            extra={
                "text_chars": len(text),
                "analysis_chunk_count": len(analysis_chunks),
                "semantic_boundary_count": len(set(semantic_boundaries)),
                "final_chunk_count": len(bounded),
                "minimum_chunk_size": self.min_chunk_size,
                "maximum_chunk_size": self.max_chunk_size,
            },
        )
        for index, chunk_text in enumerate(bounded):
            yield ChunkItem(index=index, text=chunk_text, metadata={**cfg.metadata, "strategy": "semantic"})


def _fit_chunk_sizes(text: str, preferred_boundaries: list[int], minimum: int, maximum: int) -> list[str]:
    """Honor semantic boundaries where possible while enforcing character limits."""
    if not text:
        return []
    if len(text) < minimum:
        # A document shorter than the minimum cannot be split into valid chunks.
        return [text]

    cuts: list[int] = []
    start = 0
    for boundary in sorted(set(preferred_boundaries)):
        if not 0 < boundary < len(text):
            continue
        current_size = boundary - start
        remaining_size = len(text) - boundary
        if minimum <= current_size <= maximum and remaining_size >= minimum:
            cuts.append(boundary)
            start = boundary

    points = [0, *cuts, len(text)]
    chunk_ranges: list[tuple[int, int]] = []
    for region_start, region_end in zip(points, points[1:]):
        region_size = region_end - region_start
        if region_size <= maximum:
            chunk_ranges.append((region_start, region_end))
        else:
            region_cuts = _balanced_cuts(text, region_start, region_end, minimum, maximum)
            region_points = [region_start, *region_cuts, region_end]
            chunk_ranges.extend(zip(region_points, region_points[1:]))

    chunks = [text[left:right] for left, right in chunk_ranges]
    return [chunk for chunk in chunks if chunk.strip()]


def _balanced_cuts(text: str, start: int, end: int, minimum: int, maximum: int) -> list[int]:
    """Split a remainder region into balanced pieces satisfying both bounds."""
    length = end - start
    piece_count = math.ceil(length / maximum)
    if piece_count <= 1:
        return []
    cuts: list[int] = []
    cursor = start
    for part in range(1, piece_count):
        remaining_parts = piece_count - part
        low = cursor + minimum
        high = min(cursor + maximum, end - remaining_parts * minimum)
        target = round(start + length * part / piece_count)
        cut = _word_boundary(text, low, high, target)
        cuts.append(cut)
        cursor = cut
    return cuts


def _word_boundary(text: str, lower: int, upper: int, target: int) -> int:
    """Choose a nearby whitespace boundary, or an exact character boundary."""
    target = max(lower, min(upper, target))
    left_space = text.rfind(" ", lower, target)
    right_space = text.find(" ", target, upper + 1)
    candidates = [position + 1 for position in (left_space, right_space) if position >= 0]
    candidates = [position for position in candidates if lower <= position <= upper]
    if not candidates:
        return target
    return min(candidates, key=lambda position: abs(position - target))


def cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int((len(ordered) - 1) * (pct / 100))))
    return ordered[idx]
