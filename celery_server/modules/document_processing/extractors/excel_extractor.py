"""Excel/CSV extractor strategy."""

import csv
import io

from modules.document_processing.extractors.base import ExtractorStrategy


class ExcelExtractor(ExtractorStrategy):
    """Extract rows from spreadsheet-like data sources."""

    async def extract(self, filename: str, content: bytes) -> str:
        text = content.decode("utf-8-sig", errors="replace")
        rows = list(csv.reader(io.StringIO(text)))
        return "\n".join(" | ".join(cell.strip() for cell in row) for row in rows)
