"""Local file-system storage adapter."""

from pathlib import Path

from modules.document_processing.storage.base import StorageAdapter


class LocalStorageAdapter(StorageAdapter):
    """Read and write document bytes on the local filesystem."""

    def __init__(self, root_dir: str = "storage/uploads") -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    async def download(self, key: str) -> bytes:
        return (self.root_dir / key).read_bytes()

    async def upload(self, key: str, content: bytes, content_type: str) -> dict:
        target = self.root_dir / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return {"key": key, "size": len(content), "content_type": content_type}
