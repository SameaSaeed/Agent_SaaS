import asyncio

from modules.chunking import ChunkingFactory, ChunkingRegistry
from modules.chunking.base import ChunkingConfig


def test_chunking_registry_exposes_supported_strategies():
    registry = ChunkingRegistry()
    names = set(registry.names())
    expected = {"fixed", "recursive", "semantic", "agentic", "hierarchical", "sentence", "markdown"}
    assert expected.issubset(names)


def test_chunking_factory_creates_fixed_strategy():
    config = ChunkingConfig(strategy="fixed", chunk_size=100, overlap=10)
    strategy = ChunkingFactory.create(config)
    assert strategy is not None


def test_recursive_config_defaults_missing_values_and_chunks_text():
    config = ChunkingConfig(strategy="recursive", chunk_size=None, overlap=None)
    strategy = ChunkingFactory.create(config)

    assert config.chunk_size == 500
    assert config.overlap == 200
    chunks = asyncio.run(strategy.chunk("some text " * 100, config))
    assert chunks


def test_short_document_produces_one_chunk():
    from modules.chunking.legacy_pipeline import ChunkingPipeline

    config = ChunkingConfig(strategy="fixed", chunk_size=1000, overlap=0)
    pipeline = ChunkingPipeline()

    chunks = asyncio.run(pipeline.run("short document text", {"source_name": "short.txt"}, strategy=config))

    assert len(chunks) == 1
    assert chunks[0].text == "short document text"
    assert chunks[0].index == 0
    assert chunks[0].metadata["single_chunk"] is True


def test_semantic_short_document_produces_one_chunk():
    from modules.chunking.legacy_pipeline import ChunkingPipeline

    config = ChunkingConfig(strategy="semantic", min_chunk_size=1500, max_chunk_size=10000)
    pipeline = ChunkingPipeline()

    chunks = asyncio.run(pipeline.run("small text", {"source_name": "small.txt"}, strategy=config))

    assert len(chunks) == 1
    assert chunks[0].text == "small text"
