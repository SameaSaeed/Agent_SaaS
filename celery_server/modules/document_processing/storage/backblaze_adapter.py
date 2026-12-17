"""Backblaze adapter mapping to the existing object adapter implementation."""

from modules.document_processing.storage.base import StorageAdapter
from infrastructure.storage.adapters import BackblazeStorageAdapter as ExistingBackblazeAdapter


class BackblazeStorageAdapter(StorageAdapter):
    """Adapter around the existing Backblaze client implementation."""

    def __init__(self) -> None:
        self._adapter = ExistingBackblazeAdapter()

    async def download(self, key: str) -> bytes:
        return await self._adapter.download(key)

    async def upload(self, key: str, content: bytes, content_type: str) -> dict:
        metadata = await self._adapter.upload(key, content, content_type)
        return {"key": metadata.key, "size": metadata.size_bytes, "content_type": metadata.content_type}
