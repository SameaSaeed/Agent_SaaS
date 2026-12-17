"""Image extractor strategy."""

from modules.document_processing.extractors.base import ExtractorStrategy


class ImageExtractor(ExtractorStrategy):
    """Placeholder extractor for image documents; returns OCR-ready content placeholder."""

    async def extract(self, filename: str, content: bytes) -> str:
        return f"[Image document: {filename}]\nImage content not OCR-processed in this local implementation."
