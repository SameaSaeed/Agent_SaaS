"""Parse Markdown into source-preserving blocks and a heading tree."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from markdown_it import MarkdownIt

logger = logging.getLogger(__name__)

_TOP_LEVEL_KINDS = {
    "heading_open": "heading",
    "paragraph_open": "paragraph",
    "fence": "code",
    "code_block": "code",
    "table_open": "table",
    "bullet_list_open": "list",
    "ordered_list_open": "list",
    "blockquote_open": "blockquote",
    "html_block": "html",
    "hr": "hr",
}
_FRONT_MATTER = re.compile(r"\A---[ \t]*\n.*?\n(?:---|\.\.\.)[ \t]*(?:\n|\Z)", re.DOTALL)


@dataclass(frozen=True)
class Block:
    """One top-level Markdown block with its original source text."""

    kind: str
    text: str
    level: int = 0
    title: str = ""


@dataclass
class Section:
    """A heading and its content; level 0 is the document root."""

    level: int
    title: str
    heading: str
    blocks: list[Block] = field(default_factory=list)
    children: list["Section"] = field(default_factory=list)

    def heading_line(self) -> str:
        """Normalized ATX heading used as context in descendant chunks."""
        return f"{'#' * self.level} {self.title}".rstrip() if self.level else ""

    def body(self) -> str:
        """Heading plus direct content, without subsections."""
        return _join([self.heading, *(block.text for block in self.blocks)])

    def render(self) -> str:
        """Heading, direct content, and every subsection."""
        return _join([self.body(), *(child.render() for child in self.children)])


def normalize_markdown(text: str) -> str:
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")


def parse_blocks(text: str) -> list[Block]:
    """Split Markdown into top-level blocks, keeping each block's exact source.

    Fenced code, tables and lists stay whole. Lines the parser emits no token
    for (for example link reference definitions) are kept as ``other`` blocks.
    """
    text = normalize_markdown(text)
    if not text.strip():
        return []

    blocks: list[Block] = []
    front_matter = _FRONT_MATTER.match(text)
    if front_matter:
        blocks.append(Block("front_matter", front_matter.group(0).strip()))
        text = text[front_matter.end():]

    lines = text.split("\n")
    try:
        tokens = MarkdownIt("commonmark", {"html": True}).enable("table").parse(text)
    except Exception:
        logger.warning("Markdown parsing failed; falling back to paragraph blocks", exc_info=True)
        return blocks + _paragraph_blocks(text)

    covered = 0
    for position, token in enumerate(tokens):
        kind = _TOP_LEVEL_KINDS.get(token.type)
        if kind is None or token.level != 0 or not token.map:
            continue
        start, end = token.map
        if start < covered:
            continue
        blocks.extend(_gap_block(lines, covered, start))
        source = "\n".join(lines[start:end]).strip("\n")
        if kind == "heading":
            title = tokens[position + 1].content.strip() if position + 1 < len(tokens) else ""
            blocks.append(Block("heading", source, level=int(token.tag[1]), title=title))
        elif source.strip():
            blocks.append(Block(kind, source))
        covered = end
    blocks.extend(_gap_block(lines, covered, len(lines)))
    return blocks


def build_section_tree(blocks: list[Block], max_heading_level: int = 4) -> Section:
    """Nest blocks under H1..H{max_heading_level}; deeper headings stay as content."""
    root = Section(level=0, title="", heading="")
    stack = [root]
    for block in blocks:
        if block.kind == "heading" and block.level <= max_heading_level:
            while stack[-1].level >= block.level:
                stack.pop()
            section = Section(level=block.level, title=block.title, heading=block.text)
            stack[-1].children.append(section)
            stack.append(section)
        else:
            stack[-1].blocks.append(block)
    return root


def _gap_block(lines: list[str], start: int, end: int) -> list[Block]:
    gap = "\n".join(lines[start:end]).strip("\n")
    return [Block("other", gap)] if gap.strip() else []


def _paragraph_blocks(text: str) -> list[Block]:
    return [Block("paragraph", part.strip("\n")) for part in re.split(r"\n\s*\n", text) if part.strip()]


def _join(parts: list[str]) -> str:
    return "\n\n".join(part for part in parts if part and part.strip())
