"""Compatibility parser registry for the old modules.document_processing API."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from html.parser import HTMLParser
from mimetypes import guess_extension
from pathlib import PurePosixPath
from typing import Any

from docx import Document

from modules.document_processing.pdf import pdf_to_markdown_async
from shared.config.config import settings


class DocumentParseError(ValueError):
    """Raised when a document cannot be parsed."""

    def __init__(self, message: str = "Unsupported or invalid document") -> None:
        super().__init__(message)
        self.message = message


@dataclass
class ParsedDocument:
    """Normalized parsed document payload."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def normalize_document_text(text: str) -> str:
    """Normalize whitespace without changing the text content more than needed."""
    if not text:
        return ""
    return "\n".join(line.rstrip() for line in text.splitlines()).strip()


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text:
            self._parts.append(text)

    def text(self) -> str:
        return "\n\n".join(self._parts)


class DocumentParserRegistry:
    """Parse known document types using the older modules.document_processing API surface."""

    async def parse(self, filename: str, content: bytes) -> ParsedDocument:
        suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
        metadata: dict[str, Any] = {"extension": f".{suffix}", "filename": filename}
        if suffix in {"txt", "md", "markdown", "csv"}:
            text = content.decode("utf-8", errors="replace")
            return ParsedDocument(normalize_document_text(text), metadata)
        if suffix in {"html", "htm"}:
            parser = _HTMLTextExtractor()
            parser.feed(content.decode("utf-8", errors="replace"))
            return ParsedDocument(normalize_document_text(parser.text()), {**metadata, "html": True})
        if suffix == "docx":
            doc = Document(io.BytesIO(content))
            paragraphs = [paragraph.text.strip() for paragraph in doc.paragraphs if paragraph.text.strip()]
            tables: list[str] = []
            for table in doc.tables:
                rows = []
                for row in table.rows:
                    rows.append(" | ".join(cell.text.strip() for cell in row.cells if cell.text.strip()))
                tables.extend(row for row in rows if row)
            text = "\n\n".join(paragraphs + tables)
            return ParsedDocument(normalize_document_text(text), {**metadata, "table_count": len(doc.tables)})
        if suffix == "pdf":
            try:
                pdf = await pdf_to_markdown_async(content, use_ocr=settings.PDF_OCR_ENABLED)
            except Exception as exc:
                raise DocumentParseError("Unable to parse PDF document") from exc
            return ParsedDocument(
                normalize_document_text(pdf.text),
                {**metadata, "page_count": pdf.page_count, "format": "markdown"},
            )
        if suffix in {"doc"}:
            raise DocumentParseError("Legacy .doc parsing is not supported in the compatibility layer.")
        raise DocumentParseError(f"Unsupported document type: {filename}")
