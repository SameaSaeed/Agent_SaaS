"""Extractor factory."""

from modules.document_processing.extractors.base import ExtractorStrategy
from modules.document_processing.extractors.docx_extractor import DocxExtractor
from modules.document_processing.extractors.excel_extractor import ExcelExtractor
from modules.document_processing.extractors.image_extractor import ImageExtractor
from modules.document_processing.extractors.markdown_extractor import MarkdownExtractor
from modules.document_processing.extractors.pdf_extractor import PdfExtractor
from modules.document_processing.extractors.pptx_extractor import PptxExtractor
from modules.document_processing.extractors.text_extractor import TextExtractor


class ExtractorFactory:
    """Create an extractor based on the file extension."""

    @staticmethod
    def create(filename: str) -> ExtractorStrategy:
        suffix = filename.lower().split(".")[-1]
        if suffix in {"pdf"}:
            return PdfExtractor()
        if suffix in {"docx", "doc"}:
            return DocxExtractor()
        if suffix in {"xlsx", "xls", "csv"}:
            return ExcelExtractor()
        if suffix in {"pptx", "ppt"}:
            return PptxExtractor()
        if suffix in {"png", "jpg", "jpeg", "gif", "bmp", "webp"}:
            return ImageExtractor()
        if suffix in {"md", "markdown"}:
            return MarkdownExtractor()
        if suffix in {"txt", "html", "htm"}:
            return TextExtractor()
        raise ValueError(f"Unsupported extractor for file: {filename}")
