"""PDF text extractor strategy."""

from modules.document_processing.extractors.base import ExtractorStrategy
from modules.document_processing.pdf import pdf_to_markdown_async
from shared.config.config import settings


class PdfExtractor(ExtractorStrategy):
    """Extract Markdown text from PDF documents using PyMuPDF4LLM."""

    async def extract(self, filename: str, content: bytes) -> str:
        try:
            pdf = await pdf_to_markdown_async(content, use_ocr=settings.PDF_OCR_ENABLED)
        except Exception as exc:
            raise ValueError(f"Could not extract text from PDF: {filename}") from exc
        return pdf.text
