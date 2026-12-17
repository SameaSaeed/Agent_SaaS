"""Plain-text extractor strategy."""

from modules.document_processing.extractors.base import ExtractorStrategy


class TextExtractor(ExtractorStrategy):
    """Decode UTF-8 and normalize common text formats."""

    async def extract(self, filename: str, content: bytes) -> str:
        try:
            return content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Could not decode text in {filename}") from exc
