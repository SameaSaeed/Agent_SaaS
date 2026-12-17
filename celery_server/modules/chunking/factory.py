"""Factory for creating chunking strategies by name."""

from __future__ import annotations

from modules.chunking.base import ChunkingConfig, ChunkingStrategy
from modules.chunking.strategies.agentic import AgenticChunker
from modules.chunking.strategies.fixed import FixedChunker
from modules.chunking.strategies.hierarchical import HierarchicalChunker
from modules.chunking.strategies.markdown import MarkdownAwareChunker
from modules.chunking.strategies.recursive import RecursiveChunker
from modules.chunking.strategies.semantic import SemanticChunker
from modules.chunking.strategies.sentence import SentenceChunker


class ChunkingFactory:
    """Build the requested chunking strategy."""

    @staticmethod
    def create(config: ChunkingConfig, **dependencies: object) -> ChunkingStrategy:
        strategy_name = (config.strategy or "fixed").lower()
        if strategy_name == "fixed":
            return FixedChunker(chunk_size=config.chunk_size, overlap=config.overlap)
        if strategy_name == "recursive":
            overlap = config.overlap if config.overlap is not None else max(0, config.chunk_size // 5)
            return RecursiveChunker(chunk_size=config.chunk_size, overlap=overlap)
        if strategy_name == "semantic":
            return SemanticChunker(
                embeddings=dependencies.get("embeddings"),
                min_chunk_size=config.min_chunk_size,
                max_chunk_size=config.max_chunk_size,
                breakpoint_percentile=config.breakpoint_percentile,
            )
        if strategy_name == "agentic":
            return AgenticChunker(
                selector=dependencies.get("selector"),
                min_chunk_size=config.min_chunk_size,
                max_chunk_size=config.max_chunk_size,
            )
        if strategy_name == "hierarchical":
            return HierarchicalChunker(
                chunk_size=config.chunk_size,
                overlap=config.overlap,
                min_chunk_size=config.min_chunk_size,
            )
        if strategy_name == "sentence":
            return SentenceChunker(
                chunk_size=config.chunk_size,
                overlap=config.overlap,
            )
        if strategy_name == "markdown":
            return MarkdownAwareChunker(
                chunk_size=config.chunk_size,
                overlap=config.overlap,
                max_chunk_size=config.max_chunk_size,
                min_chunk_size=config.min_chunk_size,
            )
        raise ValueError(f"Unsupported chunking strategy: {config.strategy}")
