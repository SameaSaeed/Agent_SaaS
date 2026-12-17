"""Object storage provider selection contract."""

from enum import StrEnum
from typing import Protocol

from infrastructure.storage.base import ObjectStorage


class ObjectStorageProvider(StrEnum):
    """Supported object storage providers."""

    S3 = "s3"
    BACKBLAZE = "backblaze"


class StorageFactory(Protocol):
    """Create the configured approved storage adapter."""

    def create(self, provider: ObjectStorageProvider) -> ObjectStorage: ...
