"""Schemas that describe provider configuration and embedding responses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class EmbeddingProviderConfig:
    """Configuration values needed to create a provider instance."""

    provider: str = "ollama"
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    dimensions: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_kwargs(self) -> dict[str, Any]:
        data = {"model": self.model, "api_key": self.api_key, "base_url": self.base_url, "dimensions": self.dimensions}
        if self.extra:
            data.update(self.extra)
        return {key: value for key, value in data.items() if value is not None}


@dataclass(slots=True)
class EmbeddingRecord:
    """Simple DTO for generated embedding output."""

    text: str
    vector: list[float]
    provider: str
    model: str
