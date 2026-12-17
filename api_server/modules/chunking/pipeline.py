"""Chunking pipeline that resolves the strategy and executes it."""

from modules.chunking.base import ChunkingConfig, ChunkingResult
from modules.chunking.factory import ChunkingFactory


class ChunkingPipeline:
    """Concrete pipeline that picks a strategy and runs it."""

    def __init__(self, *, factory: type[ChunkingFactory] = ChunkingFactory) -> None:
        self._factory = factory

    async def run(self, text: str, config: ChunkingConfig, **dependencies: object) -> ChunkingResult:
        strategy = self._factory.create(config, **dependencies)
        chunks = await strategy.chunk(text, config)
        return ChunkingResult(chunks=chunks, strategy=config.strategy, metadata=config.metadata)
