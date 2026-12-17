"""Private object storage interface and metadata models."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ObjectMetadata:
    """Metadata for a tenant-owned object."""

    key: str
    size_bytes: int
    content_type: str | None = None
    etag: str | None = None


class ObjectStorage(Protocol):
    """Provider-independent private object storage interface."""

    async def upload(
        self,
        key: str,
        content: bytes,
        content_type: str,
    ) -> ObjectMetadata: ...

    async def download(self, key: str) -> bytes: ...

    async def create_upload_url(
        self,
        key: str,
        expires_in_seconds: int,
        content_type: str,
        content_length: int,
    ) -> str: ...

    async def create_download_url(self, key: str, expires_in_seconds: int) -> str: ...

    async def delete(self, key: str) -> None: ...

    async def copy(self, source_key: str, destination_key: str) -> ObjectMetadata: ...

    async def exists(self, key: str) -> bool: ...

    async def get_metadata(self, key: str) -> ObjectMetadata: ...

    async def read_prefix(self, key: str, byte_count: int) -> bytes: ...
