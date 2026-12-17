"""PDF to Markdown conversion with PyMuPDF4LLM."""

from __future__ import annotations

import asyncio
import os
import tempfile
from dataclasses import dataclass

import pymupdf4llm


@dataclass(frozen=True)
class PdfMarkdown:
    """Markdown text of a PDF and its page count."""

    text: str
    page_count: int


def pdf_to_markdown(content: bytes, *, use_ocr: bool = True) -> PdfMarkdown:
    """Convert PDF bytes to Markdown, one section per page.

    PyMuPDF4LLM opens documents by path, so the bytes are written to a private
    temporary file that is always removed afterwards.
    """
    descriptor, path = tempfile.mkstemp(suffix=".pdf")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
        pages = pymupdf4llm.to_markdown(path, page_chunks=True, use_ocr=use_ocr, show_progress=False)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return PdfMarkdown(
        text="\n\n".join(str(page.get("text", "")) for page in pages),
        page_count=len(pages),
    )


async def pdf_to_markdown_async(content: bytes, *, use_ocr: bool = True) -> PdfMarkdown:
    """Run the CPU-heavy conversion off the event loop."""
    return await asyncio.to_thread(pdf_to_markdown, content, use_ocr=use_ocr)
