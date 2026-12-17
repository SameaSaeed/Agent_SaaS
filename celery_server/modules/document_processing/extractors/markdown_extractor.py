"""Markdown text extractor strategy."""

from modules.document_processing.extractors.base import ExtractorStrategy


class MarkdownExtractor(ExtractorStrategy):
    """Decode Markdown as UTF-8 text while preserving its structure."""

    async def extract(self, filename: str, content: bytes) -> str:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Could not decode Markdown in {filename}") from exc

        return "\n".join(line.rstrip() for line in text.splitlines()).strip()
