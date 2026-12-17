"""Registry for chunking strategies."""

from __future__ import annotations

from typing import Any, Callable

from modules.chunking.base import ChunkingConfig, ChunkingStrategy
from modules.chunking.factory import ChunkingFactory


class ChunkingRegistry:
    """Register and resolve chunking strategies by name."""

    def __init__(self) -> None:
        self._strategies: dict[str, Callable[..., ChunkingStrategy]] = {}
        self._register_default()

    def _register_default(self) -> None:
        for name in ("fixed", "recursive", "semantic", "agentic", "hierarchical", "sentence", "markdown"):
            self.register(name, self._build_factory(name))

    def _build_factory(self, strategy_name: str) -> Callable[..., ChunkingStrategy]:
        def factory(config: ChunkingConfig | None = None, **dependencies: Any) -> ChunkingStrategy:
            effective_config = config or ChunkingConfig(strategy=strategy_name)
            effective_config.strategy = strategy_name
            return ChunkingFactory.create(effective_config, **dependencies)

        return factory

    def register(self, name: str, factory: Callable[..., ChunkingStrategy]) -> None:
        self._strategies[name.lower()] = factory

    def get(self, name: str) -> Callable[..., ChunkingStrategy]:
        strategy_name = name.lower()
        if strategy_name not in self._strategies:
            raise ValueError(f"Unsupported chunking strategy: {name}")
        return self._strategies[strategy_name]

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._strategies))
