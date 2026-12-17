"""Document extraction pipeline combining storage + extractor strategies."""

from modules.document_processing.extractors.factory import ExtractorFactory
from modules.document_processing.storage.factory import StorageFactory


class ExtractionPipeline:
    """Pipeline that downloads a document, selects an extractor, and normalizes the text."""

    def __init__(self, storage_provider: str = "local") -> None:
        self.storage = StorageFactory.create(storage_provider)

    async def run(self, key: str, filename: str) -> str:
        content = await self.storage.download(key)
        extractor = ExtractorFactory.create(filename)
        return await extractor.extract(filename, content)
