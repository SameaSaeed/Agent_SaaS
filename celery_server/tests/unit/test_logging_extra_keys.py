"""Guard against logging `extra` keys that collide with LogRecord attributes.

`logger.x(..., extra={"filename": ...})` raises KeyError at runtime, which turns
an error-reporting path into a crash. This scans the source for such keys.
"""

import ast
import asyncio
import logging
from pathlib import Path

import pytest

from modules.document_processing.parsers import DocumentParseError
from modules.document_processing.pipeline import DocumentProcessingPipeline
from shared.schemas.models import TenantContext

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIRS = ("worker", "infrastructure", "modules", "shared")
RESERVED = set(vars(logging.LogRecord("name", logging.INFO, "path", 1, "msg", (), None))) | {"message", "asctime"}


def _reserved_extra_keys() -> list[str]:
    problems: list[str] = []
    for directory in SOURCE_DIRS:
        for path in (ROOT / directory).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                for keyword in node.keywords:
                    if keyword.arg != "extra" or not isinstance(keyword.value, ast.Dict):
                        continue
                    for key in keyword.value.keys:
                        if isinstance(key, ast.Constant) and key.value in RESERVED:
                            problems.append(f"{path.relative_to(ROOT)}:{key.lineno} uses reserved key {key.value!r}")
    return problems


def test_no_log_call_uses_a_reserved_logrecord_key():
    assert _reserved_extra_keys() == []


class _EmptyParser:
    async def parse(self, filename, content):
        return type("Parsed", (), {"text": "   ", "metadata": {}})()


def test_document_without_text_raises_parse_error_not_logging_error():
    pipeline = DocumentProcessingPipeline(
        parser_registry=_EmptyParser(),
        chunking_pipeline=None,
        embedding_provider=None,
        vector_store=None,
    )
    with pytest.raises(DocumentParseError, match="no extractable text"):
        asyncio.run(
            pipeline.process(
                filename="empty.pdf",
                content=b"",
                context=TenantContext(tenant_id="t", user_id="u"),
                chatbot_id="bot",
                upload_id="up",
                chunking=None,
                source_name="",
            )
        )
