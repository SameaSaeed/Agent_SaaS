"""Tests for document parsers, chunk strategies, and safe ZIP extraction."""

import asyncio
import io
import zipfile

import pytest
from docx import Document

from modules.chunking.base import ChunkItem, ChunkingConfig
from modules.chunking.factory import ChunkingFactory
from modules.chunking.strategies import (
    AgenticChunker,
    FixedSizeChunker,
    RecursiveChunker,
)
from modules.chunking.strategies.semantic import SemanticChunker
from modules.document_processing.archive import ArchiveExtractionError, SafeZipExtractor
from modules.document_processing.parsers import DocumentParseError, DocumentParserRegistry
from modules.document_processing.pipeline import DocumentProcessingPipeline
from shared.config.config import Settings
from shared.schemas.models import TenantContext


class FakeEmbeddingProvider:
    @property
    def metadata(self):
        return None

    async def embed_documents(self, texts):
        return [[float(index + 1), 1.0] for index, _ in enumerate(texts)]

    async def embed_query(self, text):
        return [1.0, 1.0]


class FakeBoundarySelector:
    async def select_boundaries(self, sentences):
        return [2]


def test_parser_selects_by_extension_and_extracts_text():
    parser = DocumentParserRegistry()
    parsed = asyncio.run(parser.parse("readme.md", b"# Title\n\nBody"))
    assert parsed.text == "# Title\n\nBody"
    assert parsed.metadata["extension"] == ".md"


def test_parser_reports_invalid_pdf_with_safe_parse_error():
    with pytest.raises(DocumentParseError):
        asyncio.run(DocumentParserRegistry().parse("broken.pdf", b"not a pdf"))


def test_docx_parser_extracts_paragraphs_and_tables():
    document = Document()
    document.add_paragraph("Main paragraph")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "First"
    table.cell(0, 1).text = "Second"
    buffer = io.BytesIO()
    document.save(buffer)

    parsed = asyncio.run(DocumentParserRegistry().parse("record.docx", buffer.getvalue()))
    assert "Main paragraph" in parsed.text
    assert "First | Second" in parsed.text
    assert parsed.metadata["table_count"] == 1


def test_fixed_and_recursive_chunkers_enforce_bounds_and_overlap():
    text = "abcdefghij" * 10
    fixed = asyncio.run(FixedSizeChunker(chunk_size=20, overlap=0).split(text, {}))
    recursive = asyncio.run(RecursiveChunker(chunk_size=20, overlap=5).split(text, {}))
    assert fixed and all(len(chunk.content) <= 20 for chunk in fixed)
    assert recursive and all(len(chunk.content) <= 20 for chunk in recursive)
    assert fixed[0].index == 0 and fixed[-1].index == len(fixed) - 1


def test_recursive_chunker_uses_requested_size_and_keeps_final_remainder():
    text = "x" * 2500
    config = ChunkingConfig(strategy="recursive", chunk_size=1000, overlap=0)
    chunks = asyncio.run(RecursiveChunker(chunk_size=1000, overlap=0).chunk(text, config))

    assert [len(chunk.content) for chunk in chunks] == [1000, 1000, 500]
    assert "".join(chunk.content for chunk in chunks) == text


def test_recursive_chunker_ignores_early_line_breaks_that_make_tiny_chunks():
    text = "".join(f"line {index:03d} " + ("x" * 90) + "\n" for index in range(12))
    config = ChunkingConfig(strategy="recursive", chunk_size=500, overlap=0)
    chunks = asyncio.run(RecursiveChunker(chunk_size=500, overlap=0).chunk(text, config))

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 500 for chunk in chunks)
    assert all(len(chunk.content) >= 200 for chunk in chunks[:-1])


def test_chunker_factory_defaults_recursive():
    config = ChunkingConfig(strategy="recursive", chunk_size=500, overlap=100)
    chunker = ChunkingFactory.create(config)
    chunks = asyncio.run(chunker.chunk("paragraph " * 100, config))
    assert chunks
    assert all(len(chunk.text) <= 500 for chunk in chunks)


def test_agentic_chunker_uses_boundary_selector():
    chunker = AgenticChunker(FakeBoundarySelector(), min_chunk_size=1, max_chunk_size=100)
    chunks = asyncio.run(chunker.split("One. Two. Three. Four.", {}))
    assert len(chunks) >= 2
    assert all(chunk.metadata["strategy"] == "agentic" for chunk in chunks)


def test_semantic_chunker_defaults_to_1500_min_10000_max_and_respects_bounds():
    class SameEmbeddingProvider:
        async def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

    chunker = SemanticChunker(embeddings=SameEmbeddingProvider())
    text = " ".join(f"Sentence {index} " + ("x" * 380) + "." for index in range(40))
    chunks = asyncio.run(chunker.chunk(text))

    assert len(chunks) > 1
    assert all(1500 <= len(chunk.text) <= 10000 for chunk in chunks)


def test_semantic_chunker_splits_long_single_sentence_and_allows_short_document():
    chunker = SemanticChunker()
    long_text = "x" * 21001
    long_chunks = asyncio.run(chunker.chunk(long_text))
    short_chunks = asyncio.run(chunker.chunk("A short document."))

    assert all(1500 <= len(chunk.text) <= 10000 for chunk in long_chunks)
    assert "".join(chunk.text for chunk in long_chunks) == long_text
    assert len(short_chunks) == 1
    assert short_chunks[0].text == "A short document."


def test_semantic_chunker_rejects_impossible_minimum_and_maximum_pair():
    with pytest.raises(ValueError, match="large enough"):
        SemanticChunker(min_chunk_size=6000, max_chunk_size=10000)


def test_semantic_chunker_analyzes_recursive_windows_of_2000_with_500_overlap():
    class RecordingEmbeddingProvider:
        def __init__(self):
            self.texts = []

        async def embed_documents(self, texts):
            self.texts.extend(texts)
            return [[float(len(self.texts) % 2), 1.0] for _ in texts]

    text = "0123456789" * 2200
    provider = RecordingEmbeddingProvider()
    chunker = SemanticChunker(embeddings=provider)
    analysis_config = ChunkingConfig(strategy="recursive", chunk_size=2000, overlap=500)
    expected_analysis = asyncio.run(RecursiveChunker(2000, 500).chunk(text, analysis_config))

    final_chunks = asyncio.run(chunker.chunk(text))

    assert provider.texts == [chunk.text for chunk in expected_analysis]
    assert len(provider.texts) > 1
    assert all(len(analysis_text) <= 2000 for analysis_text in provider.texts)
    assert all(left[-500:] == right[:500] for left, right in zip(provider.texts, provider.texts[1:]))
    assert all(1500 <= len(chunk.text) <= 10000 for chunk in final_chunks)
    assert "".join(chunk.text for chunk in final_chunks) == text


def test_document_pipeline_batches_embedding_and_upsert(caplog):
    caplog.set_level("INFO", logger="modules.document_processing.pipeline")
    events = []

    class StreamingChunks:
        async def stream(self, text, metadata, *, strategy):
            yield ChunkItem(0, "first chunk", metadata)
            yield ChunkItem(1, "second chunk", metadata)

    class Embeddings:
        @property
        def metadata(self):
            return type("Metadata", (), {"model_name": "fake-model"})()

        async def embed_documents(self, texts):
            events.append("embed:" + ",".join(texts))
            return [[1.0, 2.0] for _ in texts]

    class VectorStore:
        async def upsert(self, context, chunks, vectors):
            events.append("upsert:" + ",".join(chunk.text for chunk in chunks))
            return tuple(f"vector-{chunk.index}" for chunk in chunks)

    pipeline = DocumentProcessingPipeline(
        parser_registry=DocumentParserRegistry(),
        chunking_pipeline=StreamingChunks(),
        embedding_provider=Embeddings(),
        vector_store=VectorStore(),
    )
    rows = asyncio.run(
        pipeline.process(
            filename="guide.txt",
            content=b"source text",
            context=TenantContext(tenant_id="tenant", user_id="user"),
            chatbot_id="chatbot",
            upload_id="upload",
            chunking=ChunkingConfig(strategy="fixed"),
            source_name="",
        )
    )

    assert events == [
        "embed:first chunk",
        "upsert:first chunk",
        "embed:second chunk",
        "upsert:second chunk",
    ]
    assert [row["vector_id"] for row in rows] == ["vector-0", "vector-1"]
    embedded_logs = [record for record in caplog.records if record.message == "Training chunk embedded"]
    assert [record.embedded_chunk_count for record in embedded_logs] == [1, 2]


def test_zip_extractor_extracts_only_supported_files():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("folder/readme.txt", "document text")
        archive.writestr("ignored.exe", b"binary")
        archive.writestr("nested.zip", b"PK\x03\x04nested")
    extractor = SafeZipExtractor(Settings())

    members = extractor.extract("bundle.zip", buffer.getvalue())
    assert [(member.name, member.content) for member in members] == [
        ("folder/readme.txt", b"document text")
    ]


def test_zip_extractor_rejects_path_traversal():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("../escape.txt", "unsafe")

    with pytest.raises(ArchiveExtractionError) as error:
        SafeZipExtractor(Settings()).extract("bundle.zip", buffer.getvalue())
    assert error.value.code == "unsafe_zip_path"


def test_recursive_chunker_never_advances_one_character_at_a_time():
    text = "# Pricing\n\n" + ("- Feature item\n" * 40)
    config = ChunkingConfig(strategy="recursive", chunk_size=100, overlap=30)
    chunks = asyncio.run(RecursiveChunker(chunk_size=100, overlap=30).chunk(text, config))

    assert len(chunks) < 20
    assert all(chunk.index == index for index, chunk in enumerate(chunks))
    assert all(len(chunk.content) <= 100 for chunk in chunks)
