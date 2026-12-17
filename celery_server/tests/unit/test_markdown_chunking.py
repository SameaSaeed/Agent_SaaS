"""Structure-aware Markdown chunking tests."""

import asyncio

import pytest

from modules.chunking.base import ChunkingConfig
from modules.chunking.factory import ChunkingFactory
from modules.chunking.legacy_pipeline import ChunkingPipeline
from modules.chunking.markdown import (
    ApproximateTokenCounter,
    MarkdownChunker,
    MarkdownChunkingOptions,
    build_section_tree,
    chunk_markdown,
    get_token_counter,
    parse_blocks,
)
from modules.chunking.strategies.markdown import MarkdownAwareChunker


class WordCounter:
    """One token per whitespace-separated word: predictable sizes for structure tests."""

    name = "words"

    def count(self, text: str) -> int:
        return len(text.split())

    def split(self, text: str, max_tokens: int) -> list[str]:
        words = text.split()
        return [" ".join(words[i:i + max_tokens]) for i in range(0, len(words), max_tokens)]


WORDS = WordCounter()


def words(count: int, stem: str = "word") -> str:
    """Prose of `count` words with a sentence break every 10 words."""
    return " ".join(f"{stem}{i}." if i % 10 == 9 else f"{stem}{i}" for i in range(count))


def options(**overrides) -> MarkdownChunkingOptions:
    values = {"target_tokens": 100, "max_tokens": 400, "overlap_tokens": 20, "min_tokens": 15, **overrides}
    return MarkdownChunkingOptions(**values)


def run(text: str, **overrides):
    return chunk_markdown(text, options(**overrides), WORDS)


# --- Parsing ---------------------------------------------------------------------


def test_parser_keeps_code_tables_and_lists_as_whole_blocks():
    text = "# T\n\nIntro\n\n```py\n# not a heading\nx = 1\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n- one\n- two\n  - nested"
    kinds = [block.kind for block in parse_blocks(text)]
    assert kinds == ["heading", "paragraph", "code", "table", "list"]
    code = parse_blocks(text)[2].text
    assert code.startswith("```py") and code.endswith("```") and "# not a heading" in code


def test_section_tree_nests_h1_to_h4_and_keeps_h5_as_content():
    tree = build_section_tree(parse_blocks("# A\n\n## B\n\n### C\n\n#### D\n\n##### E\n\ntext"))
    a = tree.children[0]
    d = a.children[0].children[0].children[0]
    assert (a.title, d.title, d.level) == ("A", "D", 4)
    assert [block.kind for block in d.blocks] == ["heading", "paragraph"]


def test_front_matter_is_not_parsed_as_a_heading():
    blocks = parse_blocks("---\ntitle: Doc\n---\n\n# Real\n\nBody")
    assert blocks[0].kind == "front_matter"
    assert [block.title for block in blocks if block.kind == "heading"] == ["Real"]


# --- Heading hierarchy and context -------------------------------------------------


def test_small_document_section_stays_one_chunk():
    chunks = run("# Guide\n\n## Setup\n\nShort setup.\n\n## Usage\n\nShort usage.")
    assert len(chunks) == 1
    assert chunks[0].heading_path == ("Guide",)
    assert "## Setup" in chunks[0].text and "## Usage" in chunks[0].text


def test_every_chunk_carries_its_parent_headings():
    text = f"# Guide\n\n## Install\n\n### Linux\n\n{words(80)}\n\n### Windows\n\n{words(80)}\n\n## Usage\n\n{words(80)}"
    chunks = run(text)
    linux = next(chunk for chunk in chunks if "### Linux" in chunk.text)
    heading_lines = [line for line in linux.text.splitlines() if line.startswith("#")]
    assert heading_lines[:3] == ["# Guide", "## Install", "### Linux"]
    assert linux.heading_path == ("Guide", "Install", "Linux")
    usage = next(chunk for chunk in chunks if "## Usage" in chunk.text)
    assert usage.text.startswith("# Guide\n\n## Usage")
    assert all(chunk.text.startswith("# Guide") for chunk in chunks)


def test_continuation_pieces_repeat_the_section_heading_as_context():
    chunks = run(f"# Guide\n\n## Long\n\n{words(400)}")
    assert len(chunks) > 2
    for chunk in chunks[1:]:
        assert chunk.text.startswith("# Guide\n## Long\n\n")
        assert chunk.heading_path == ("Guide", "Long")


# --- Merging -------------------------------------------------------------------------


def test_small_sibling_sections_under_one_parent_are_merged():
    text = f"# Guide\n\n## A\n\ntiny a\n\n## B\n\ntiny b\n\n## Big\n\n{words(150)}"
    chunks = run(text)
    merged = [chunk for chunk in chunks if "## A" in chunk.text]
    assert len(merged) == 1 and "## B" in merged[0].text
    assert "## Big" not in merged[0].text or merged[0].token_count <= 100 + 15


def test_document_that_fits_the_target_is_one_chunk_whatever_its_structure():
    text = "# Alpha\n\nshort\n\n# Beta\n\nalso short\n\n# Gamma\n\n## G1\n\nmore\n\n### G2\n\nend"
    chunks = run(text)
    assert len(chunks) == 1
    assert all(f"# {title}" in chunks[0].text for title in ("Alpha", "Beta", "Gamma"))


def test_top_level_sections_stay_apart_when_the_document_is_larger_than_the_target():
    text = f"# Alpha\n\n{words(60, 'a')}\n\n# Beta\n\n{words(60, 'b')}"
    chunks = run(text)
    assert [chunk.heading_path for chunk in chunks] == [("Alpha",), ("Beta",)]


def test_tiny_section_between_large_ones_is_merged_and_order_is_kept():
    text = f"# Big1\n\n{words(250, 'a')}\n\n# Tiny\n\nok\n\n# Big2\n\n{words(250, 'b')}"
    chunks = run(text)
    assert all(chunk.token_count >= 15 for chunk in chunks)
    joined = "\n".join(chunk.text for chunk in chunks)
    assert joined.index("# Big1") < joined.index("# Tiny") < joined.index("# Big2")
    assert sum(chunk.text.count("# Tiny") for chunk in chunks) == 1


def test_long_prose_under_a_heading_is_split_at_the_target_not_kept_to_max():
    chunks = run(f"# Guide\n\n## Story\n\n{words(350)}")
    assert len(chunks) >= 4
    assert all(chunk.token_count <= 100 for chunk in chunks)


def test_merging_a_small_piece_does_not_duplicate_overlap_text():
    # 100-token target, 20 overlap: the last piece is small and folds back into the previous one.
    chunks = run(f"# Doc\n\n{words(185)}")
    joined = " ".join(chunk.text for chunk in chunks)
    last_word = "word184"
    assert joined.count(last_word) == 1
    assert all(chunk.token_count >= 15 for chunk in chunks)


def test_unrelated_subsections_of_different_parents_never_share_a_chunk():
    text = (
        f"# Alpha\n\n## A1\n\n{words(70, 'a')}\n\n## A2\n\ntiny\n\n"
        f"# Beta\n\n## B1\n\n{words(70, 'b')}\n\n## B2\n\ntiny"
    )
    for chunk in run(text):
        assert not ("Alpha" in chunk.text and "## B" in chunk.text)
        assert not ("Beta" in chunk.text and "## A" in chunk.text)


# --- Code, tables, lists ---------------------------------------------------------------


def test_code_block_within_max_is_not_split_and_keeps_its_explanation():
    # 300 words: over the 100-token target but within the 400-token maximum.
    code = "```python\n" + "\n".join(f"value_{i} = compute({i})" for i in range(100)) + "\n```"
    chunks = run(f"# Guide\n\n## Code\n\nRun the following script:\n\n{code}\n\n{words(60)}")
    code_chunks = [chunk for chunk in chunks if "```python" in chunk.text]
    assert len(code_chunks) == 1
    assert "Run the following script:" in code_chunks[0].text
    assert code_chunks[0].text.count("```") == 2
    assert code_chunks[0].chunk_type == "code"


def test_code_block_over_max_is_split_into_fenced_pieces_with_lead_in_first():
    code = "```python\n" + "\n".join(f"value_{i} = compute({i})" for i in range(600)) + "\n```"
    chunks = run(f"# Guide\n\n## Code\n\nExplanation of the script:\n\n{code}")
    pieces = [chunk for chunk in chunks if "```python" in chunk.text]
    assert len(pieces) > 1
    assert all(piece.text.count("```") == 2 for piece in pieces)
    assert "Explanation of the script:" in pieces[0].text
    assert all(piece.token_count <= 400 for piece in chunks)


def test_large_table_pieces_repeat_the_header():
    table = "| name | value |\n|---|---|\n" + "\n".join(f"| row {i} | v {i} |" for i in range(200))
    chunks = run(f"# Data\n\n{table}", max_tokens=300)
    pieces = [chunk for chunk in chunks if "| name | value |" in chunk.text]
    assert len(pieces) > 1
    assert all("|---|---|" in piece.text for piece in pieces)
    assert sum(piece.text.count("| row ") for piece in pieces) == 200


def test_list_stays_together_with_its_lead_in():
    items = "\n".join(f"- item {i} detail" for i in range(15))
    chunks = run(f"# Guide\n\n{words(60)}\n\nThe steps are:\n\n{items}\n\n{words(60, 'tail')}")
    list_chunks = [chunk for chunk in chunks if "- item 0" in chunk.text]
    assert len(list_chunks) == 1
    assert "The steps are:" in list_chunks[0].text and "- item 14" in list_chunks[0].text


def test_oversized_list_splits_between_items():
    items = "\n".join(f"- item {i} " + "detail " * 8 for i in range(100))
    chunks = run(f"# Guide\n\n{items}", max_tokens=200)
    for chunk in chunks:
        body = chunk.text.split("\n\n", 1)[-1]
        assert all(line.startswith("- item") for line in body.splitlines() if line.strip())


# --- Overlap and limits ---------------------------------------------------------------


def test_split_section_pieces_overlap_with_previous_tail():
    chunks = run(f"# Doc\n\n{words(500)}")
    assert len(chunks) > 3
    for previous, current in zip(chunks, chunks[1:]):
        assert 0 < current.overlap_tokens <= 20
        overlap = current.text.split("\n\n", 2)[1]
        assert overlap in previous.text


def test_code_is_never_repeated_as_overlap():
    code = "```sh\n" + "\n".join(f"echo {i}" for i in range(600)) + "\n```"
    chunks = run(f"# Doc\n\n{code}")
    assert all(chunk.overlap_tokens == 0 for chunk in chunks)


def test_chunks_never_exceed_max_tokens():
    huge_word = "x" * 5000
    text = f"# Doc\n\n{words(3000)}\n\n{huge_word}\n\n```\n{words(2000)}\n```"
    counter = get_token_counter()
    opts = MarkdownChunkingOptions(target_tokens=300, max_tokens=500, overlap_tokens=50, min_tokens=20)
    chunks = MarkdownChunker(opts, counter).chunk(text)
    assert chunks and max(chunk.token_count for chunk in chunks) <= 500
    assert all(counter.count(chunk.text) == chunk.token_count for chunk in chunks)


# --- Edge cases ------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "\n\n\t\n"])
def test_empty_markdown_produces_no_chunks(text):
    assert run(text) == []


def test_document_without_headings_is_split_by_paragraphs():
    text = "\n\n".join(words(40, f"p{n}_") for n in range(6))
    chunks = run(text)
    assert len(chunks) > 1
    assert all(chunk.heading_path == () for chunk in chunks)


def test_heading_only_document_is_kept():
    chunks = run("# Title\n\n## Subtitle")
    assert len(chunks) == 1 and "# Title" in chunks[0].text


def test_unclosed_code_fence_does_not_create_headings():
    chunks = run("# Real\n\n```python\nprint(1)\n# comment, not a heading\n")
    assert len(chunks) == 1
    assert chunks[0].heading_path == ("Real",)


def test_windows_line_endings_and_bom_are_normalized():
    chunks = run("﻿# Title\r\n\r\nBody text\r\n")
    assert chunks[0].text == "# Title\n\nBody text"


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_tokens": 50},
        {"overlap_tokens": 100},
        {"min_tokens": 101},
        {"target_tokens": 0},
    ],
)
def test_invalid_options_are_rejected(overrides):
    with pytest.raises(ValueError):
        options(**overrides)


def test_approximate_counter_is_used_shape_compatible():
    chunks = chunk_markdown(f"# Doc\n\n{words(500)}", options(), ApproximateTokenCounter())
    assert chunks and all(chunk.token_count <= 400 for chunk in chunks)


# --- Strategy integration ----------------------------------------------------------------


def test_strategy_emits_heading_metadata_and_keeps_scope_metadata():
    chunker = MarkdownAwareChunker(chunk_size=100, overlap=20, max_chunk_size=400, min_chunk_size=15, counter=WORDS)
    config = ChunkingConfig(strategy="markdown", metadata={"tenant_id": "t", "chatbot_id": "bot"})
    chunks = asyncio.run(chunker.chunk(f"# Guide\n\n## Part\n\n{words(300)}", config))
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
    first = chunks[0].metadata
    assert first["tenant_id"] == "t" and first["chatbot_id"] == "bot"
    assert first["heading_path"] == ["Guide", "Part"] and first["section_title"] == "Part"
    assert first["strategy"] == "markdown" and first["token_count"] > 0


def test_factory_passes_token_settings_to_markdown_strategy():
    config = ChunkingConfig(strategy="markdown", chunk_size=2048, overlap=600, max_chunk_size=24000, min_chunk_size=300)
    strategy = ChunkingFactory.create(config)
    assert isinstance(strategy, MarkdownAwareChunker)
    assert (strategy.options.target_tokens, strategy.options.max_tokens) == (2048, 24000)
    assert (strategy.options.overlap_tokens, strategy.options.min_tokens) == (600, 300)


def test_training_pipeline_runs_markdown_chunker_even_for_short_text():
    config = ChunkingConfig(strategy="markdown", chunk_size=2048, overlap=600, max_chunk_size=24000, min_chunk_size=300)
    chunks = asyncio.run(ChunkingPipeline().run("# Title\n\nShort body.", {"upload_id": "u1"}, strategy=config))
    assert len(chunks) == 1
    assert chunks[0].metadata["heading_path"] == ["Title"]
    assert chunks[0].metadata["upload_id"] == "u1"


def test_strategy_heading_metadata_strips_inline_markup():
    chunker = MarkdownAwareChunker(chunk_size=100, overlap=20, max_chunk_size=400, min_chunk_size=15, counter=WORDS)
    chunks = asyncio.run(chunker.chunk(f"# Python <mark>Guide</mark>\n\n## **Contents**\n\n{words(300)}"))
    assert chunks[0].metadata["heading_path"] == ["Python Guide", "Contents"]
    assert chunks[0].metadata["section_title"] == "Contents"
    assert "## **Contents**" in chunks[0].text


# --- Pipeline-wide small-chunk handling (char-based strategies) --------------------------

from modules.chunking.base import ChunkItem
from modules.chunking.legacy_pipeline import merge_undersized


async def _items(*texts):
    for position, text in enumerate(texts):
        yield ChunkItem(index=position, text=text, metadata={"start": position, "end": position + 1})


async def _collect(source):
    return [chunk async for chunk in source]


def test_merge_undersized_folds_tiny_tail_into_previous_without_repeating_overlap():
    first = "a" * 300 + " shared overlap text that repeats"
    tail = "shared overlap text that repeats and the end"
    chunks = asyncio.run(_collect(merge_undersized(_items(first, tail), minimum=200, limit=1000, overlap=40)))
    assert len(chunks) == 1
    assert chunks[0].text.count("shared overlap text that repeats") == 1
    assert chunks[0].text.endswith("and the end")
    assert chunks[0].metadata["end"] == 2 and chunks[0].metadata["merged_chunks"] == 2


def test_merge_undersized_drops_empty_chunks_and_renumbers():
    chunks = asyncio.run(_collect(merge_undersized(_items("x" * 300, "   ", "y" * 300), minimum=200, limit=1000)))
    assert [chunk.index for chunk in chunks] == [0, 1]
    assert [chunk.text[0] for chunk in chunks] == ["x", "y"]


def test_merge_undersized_respects_the_size_limit():
    chunks = asyncio.run(_collect(merge_undersized(_items("x" * 900, "tiny"), minimum=200, limit=500)))
    assert len(chunks) == 2


def test_merge_undersized_never_treats_a_single_shared_character_as_overlap():
    chunks = asyncio.run(_collect(merge_undersized(_items("a" * 300 + "s", "start"), minimum=200, limit=1000, overlap=100)))
    assert chunks[0].text.endswith("s\n\nstart")


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence", "hierarchical", "agentic", "markdown", "semantic"])
def test_every_strategy_returns_one_chunk_for_a_short_document_and_none_for_blank(strategy):
    config = ChunkingConfig(strategy=strategy, chunk_size=1000, overlap=0, min_chunk_size=200, max_chunk_size=1000)
    one = asyncio.run(ChunkingPipeline().run("A short document with one sentence.", {}, strategy=config))
    blank = asyncio.run(ChunkingPipeline().run("  \n\n ", {}, strategy=config))
    assert len(one) == 1 and one[0].text.endswith("one sentence.")
    assert blank == ()


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence", "hierarchical", "agentic"])
def test_char_strategies_never_emit_chunks_below_the_minimum(strategy):
    text = " ".join(f"w{i}." if i % 12 == 11 else f"w{i}" for i in range(1290))
    config = ChunkingConfig(strategy=strategy, chunk_size=1200, overlap=100 if strategy != "sentence" else 0, min_chunk_size=200, max_chunk_size=1200)
    chunks = asyncio.run(ChunkingPipeline().run(text, {}, strategy=config))
    assert len(chunks) > 1
    assert all(len(chunk.text) >= 200 for chunk in chunks)
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
