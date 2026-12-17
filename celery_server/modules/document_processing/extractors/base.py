"""Extractor strategy interface for document content processing."""

from abc import ABC, abstractmethod


class ExtractorStrategy(ABC):
    """Strategy for extracting text from one document type."""

    @abstractmethod
    async def extract(self, filename: str, content: bytes) -> str: ...
