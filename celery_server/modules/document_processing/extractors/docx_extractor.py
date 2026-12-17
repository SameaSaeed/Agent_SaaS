"""DOCX text extractor strategy."""

from docx import Document
from io import BytesIO

from modules.document_processing.extractors.base import ExtractorStrategy


class DocxExtractor(ExtractorStrategy):
    """Extract paragraph text from a .docx file."""

    async def extract(self, filename: str, content: bytes) -> str:
        document = Document(BytesIO(content))
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)
