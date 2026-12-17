"""PPTX extractor strategy."""

from pptx import Presentation
from io import BytesIO

from modules.document_processing.extractors.base import ExtractorStrategy


class PptxExtractor(ExtractorStrategy):
    """Extract slide text from a PowerPoint deck."""

    async def extract(self, filename: str, content: bytes) -> str:
        presentation = Presentation(BytesIO(content))
        slides: list[str] = []
        for slide in presentation.slides:
            texts = [shape.text for shape in slide.shapes if hasattr(shape, "text") and shape.text.strip()]
            if texts:
                slides.append("\n".join(texts))
        return "\n\n".join(slides)
