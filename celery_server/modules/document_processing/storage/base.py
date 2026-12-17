"""Storage strategy interface for document processing."""

from abc import ABC, abstractmethod


class StorageAdapter(ABC):
    """Strategy for loading document bytes from a backing store."""

    @abstractmethod
    async def download(self, key: str) -> bytes: ...

    @abstractmethod
    async def upload(self, key: str, content: bytes, content_type: str) -> dict: ...
