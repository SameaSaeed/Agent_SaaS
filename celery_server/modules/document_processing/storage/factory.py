"""Storage adapter factory."""

from modules.document_processing.storage.backblaze_adapter import BackblazeStorageAdapter
from modules.document_processing.storage.base import StorageAdapter
from modules.document_processing.storage.local_adapter import LocalStorageAdapter
from modules.document_processing.storage.s3_adapter import S3StorageAdapter


class StorageFactory:
    """Construct storage adapters by provider type."""

    @staticmethod
    def create(provider: str) -> StorageAdapter:
        provider_name = provider.lower()
        if provider_name == "local":
            return LocalStorageAdapter()
        if provider_name == "s3":
            return S3StorageAdapter()
        if provider_name == "backblaze":
            return BackblazeStorageAdapter()
        raise ValueError(f"Unsupported storage provider: {provider}")
