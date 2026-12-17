"""Facade service for the document-processing architecture."""

from modules.chunking.base import ChunkingConfig
from modules.chunking.pipeline import ChunkingPipeline
from modules.document_processing.pipelines.extraction_pipeline import ExtractionPipeline
from modules.document_processing.schemas.extracted_document import ExtractedDocument


class DocumentProcessingService:
    """Expose the pipeline as a service for callers."""

    def __init__(
        self,
        storage_provider: str = "local",
        chunking_config: ChunkingConfig | None = None,
        chunk_pipeline: ChunkingPipeline | None = None,
    ) -> None:
        self._pipeline = ExtractionPipeline(storage_provider=storage_provider)
        self._chunk_pipeline = chunk_pipeline or ChunkingPipeline()
        self._chunking_config = chunking_config or ChunkingConfig()

    async def process(self, key: str, filename: str, *, text: str | None = None, chunking_config: ChunkingConfig | None = None) -> ExtractedDocument:
        extracted_text = text if text is not None else await self._pipeline.run(key, filename)
        config = chunking_config or self._chunking_config
        result = await self._chunk_pipeline.run(extracted_text, config)
        return ExtractedDocument(
            filename=filename,
            content=extracted_text,
            storage_key=key,
            chunks=result.chunks,
        )
