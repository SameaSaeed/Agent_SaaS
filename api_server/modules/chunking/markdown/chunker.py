"""Structure-aware Markdown chunking for RAG.

Pipeline: parse blocks -> build the H1..H4 section tree -> keep whole sections
that fit the target -> pack small sibling sections together -> split oversized
sections by subsection, then block (paragraph, list, code, table), then
sentence, then word. Every chunk starts with its parent heading path, and
consecutive pieces of one split section share a prose overlap.

Sizes are tokens. ``target_tokens`` is the size chunks are packed up to;
``max_tokens`` is a hard ceiling that a single code block, table or list may
grow to before it is split. Unrelated sections (different parents) are never
merged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from modules.chunking.markdown.parser import Section, build_section_tree, parse_blocks
from modules.chunking.markdown.splitters import split_code, split_list, split_table, split_text, tail_text
from modules.chunking.markdown.tokens import TokenCounter, get_token_counter

_SEPARATOR = "\n\n"

# Defaults for the training payload's markdown chunking fields (all in tokens).
DEFAULT_TARGET_TOKENS = 2048
DEFAULT_MAX_TOKENS = 24000
DEFAULT_OVERLAP_TOKENS = 600
DEFAULT_MIN_TOKENS = 300


@dataclass(frozen=True)
class MarkdownChunkingOptions:
    """Token-based sizing for Markdown chunks."""

    target_tokens: int = DEFAULT_TARGET_TOKENS
    max_tokens: int = DEFAULT_MAX_TOKENS
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS
    min_tokens: int = DEFAULT_MIN_TOKENS
    max_heading_level: int = 4
    encoding: str = "cl100k_base"

    def __post_init__(self) -> None:
        if self.target_tokens < 1:
            raise ValueError("target_tokens must be at least 1")
        if self.max_tokens < self.target_tokens:
            raise ValueError("max_tokens must be greater than or equal to target_tokens")
        if not 0 <= self.overlap_tokens < self.target_tokens:
            raise ValueError("overlap_tokens must be between 0 and target_tokens - 1")
        if not 0 <= self.min_tokens <= self.target_tokens:
            raise ValueError("min_tokens must be between 0 and target_tokens")
        if not 1 <= self.max_heading_level <= 6:
            raise ValueError("max_heading_level must be between 1 and 6")


@dataclass(frozen=True)
class MarkdownChunk:
    """A final chunk ready for embedding."""

    text: str
    heading_path: tuple[str, ...]
    token_count: int
    chunk_type: str
    overlap_tokens: int = 0


@dataclass(frozen=True)
class _Unit:
    """A packable piece of section content."""

    text: str
    tokens: int
    kind: str
    is_paragraph: bool = False
    parts: tuple["_Unit", ...] = ()


@dataclass
class _Draft:
    content: str
    context: tuple[Section, ...]
    path: tuple[str, ...]
    kind: str
    overlap_tokens: int = 0
    overlap_text: str = ""


@dataclass
class _Buffer:
    parts: list[str] = field(default_factory=list)
    tokens: int = 0
    starts_with_heading: bool = False
    paths: list[tuple[str, ...]] = field(default_factory=list)


class MarkdownChunker:
    """Split Markdown text into heading-aware, token-bounded chunks."""

    def __init__(self, options: MarkdownChunkingOptions | None = None, counter: TokenCounter | None = None) -> None:
        self.options = options or MarkdownChunkingOptions()
        self.counter = counter or get_token_counter(self.options.encoding)

    def chunk(self, text: str) -> list[MarkdownChunk]:
        blocks = parse_blocks(text)
        if not blocks:
            return []
        root = build_section_tree(blocks, self.options.max_heading_level)
        chunks = self._finalize(self._merge_small(self._chunk_section(root, ())))
        if not chunks:
            # Heading-only documents: keep the text rather than dropping it.
            whole = root.render().strip()
            if not whole:
                return []
            return [
                MarkdownChunk(piece, (), self._count(piece), "section")
                for piece in self.counter.split(whole, self.options.max_tokens)
            ]
        return chunks

    # --- Section level -----------------------------------------------------------

    def _chunk_section(self, section: Section, ancestors: tuple[Section, ...]) -> list[_Draft]:
        path = ancestors + ((section,) if section.level else ())
        titles = tuple(item.title for item in path)
        full = section.render()
        if not full.strip():
            return []
        # A section (or the whole document) that fits the target is always one chunk.
        if self._count(full) <= self._budget(ancestors):
            only_child = section.level == 0 and not section.blocks and len(section.children) == 1
            return [_Draft(full, ancestors, (section.children[0].title,) if only_child else titles, "section")]

        # Subsections of one heading are related and may share a chunk. Top-level sections
        # share no parent heading, so they are only combined when one of them is small.
        related_children = section.level > 0
        budget = self._budget(path)
        drafts: list[_Draft] = []
        buffer = _Buffer()

        def buffer_context() -> tuple[Section, ...]:
            return ancestors if buffer.starts_with_heading else path

        def buffer_path() -> tuple[str, ...]:
            # One subsection alone keeps its own path; a mix reports the shared parent.
            return buffer.paths[0] if len(buffer.paths) == 1 else titles

        def flush() -> None:
            nonlocal buffer
            if buffer.parts:
                drafts.append(_Draft(_SEPARATOR.join(buffer.parts), buffer_context(), buffer_path(), "section"))
            buffer = _Buffer()

        body = section.body()
        if body.strip():
            body_tokens = self._count(body)
            if body_tokens <= budget:
                # A bare heading is context only; it should not hide a single subsection's own path.
                buffer = _Buffer([body], body_tokens, bool(section.heading), [titles] if section.blocks else [])
            else:
                drafts.extend(self._split_body(section, ancestors, path, budget))

        for child in section.children:
            child_text = child.render()
            if not child_text.strip():
                continue
            child_tokens = self._count(child_text)
            if child_tokens <= budget:
                small = buffer.tokens < self.options.min_tokens or child_tokens < self.options.min_tokens
                fits = buffer.tokens + 2 + child_tokens <= budget
                if buffer.parts and not (fits and (related_children or small)):
                    flush()
                buffer.tokens += child_tokens + (2 if buffer.parts else 0)
                buffer.parts.append(child_text)
                buffer.paths.append((*titles, child.title))
                continue

            sub = self._chunk_section(child, path)
            if buffer.parts and buffer.tokens < self.options.min_tokens and sub:
                merged = _SEPARATOR.join([*buffer.parts, sub[0].content])
                if self._fits_merge(merged, buffer_context()):
                    sub[0] = _Draft(merged, buffer_context(), sub[0].path, sub[0].kind, sub[0].overlap_tokens)
                    buffer = _Buffer()
            flush()  # Keep document order; undersized chunks are merged afterwards.
            drafts.extend(sub)

        if buffer.parts and buffer.tokens < self.options.min_tokens and drafts and drafts[-1].context == buffer_context():
            merged = _SEPARATOR.join([drafts[-1].content, *buffer.parts])
            if self._fits_merge(merged, buffer_context()):
                drafts[-1] = _Draft(merged, drafts[-1].context, drafts[-1].path, drafts[-1].kind, drafts[-1].overlap_tokens)
                buffer = _Buffer()
        flush()
        return drafts

    # --- Block level ---------------------------------------------------------------

    def _split_body(
        self,
        section: Section,
        ancestors: tuple[Section, ...],
        path: tuple[Section, ...],
        budget: int,
    ) -> list[_Draft]:
        """Split one section's own content (no subsections) with overlap between pieces."""
        blocks = list(section.blocks)
        units = self._units(blocks, heading=section.heading)
        overlap = self.options.overlap_tokens
        pack_budget = max(1, budget - overlap)
        chunks = self._pack(units, pack_budget)
        titles = tuple(item.title for item in path)

        drafts: list[_Draft] = []
        for position, chunk_units in enumerate(chunks):
            content = _SEPARATOR.join(unit.text for unit in chunk_units)
            overlap_text = self._overlap(chunks[position - 1]) if position and overlap else ""
            overlap_tokens = 0
            if overlap_text:
                overlap_tokens = self._count(overlap_text)
                if overlap_tokens + self._count(content) <= budget:
                    content = f"{overlap_text}{_SEPARATOR}{content}"
                else:
                    overlap_tokens, overlap_text = 0, ""
            starts_with_heading = position == 0 and bool(section.heading)
            drafts.append(
                _Draft(
                    content=content,
                    context=ancestors if starts_with_heading else path,
                    path=titles,
                    kind=_piece_kind(chunk_units),
                    overlap_tokens=overlap_tokens,
                    overlap_text=overlap_text,
                )
            )
        return drafts

    def _units(self, blocks, *, heading: str = "") -> list[_Unit]:
        kinds = {"code": "code", "table": "table", "list": "list", "heading": "heading"}
        units = [_Unit(heading, self._count(heading), "heading")] if heading else []
        units += [
            _Unit(block.text, self._count(block.text), kinds.get(block.kind, "text"), is_paragraph=block.kind == "paragraph")
            for block in blocks
        ]

        # Keep explanations with the code/table they introduce, and "...:" lead-ins with their lists.
        grouped: list[_Unit] = []
        position = 0
        while position < len(units):
            unit = units[position]
            following = units[position + 1] if position + 1 < len(units) else None
            introduces = following is not None and unit.is_paragraph and (
                following.kind in {"code", "table"}
                or (following.kind == "list" and unit.text.rstrip().endswith(":"))
            )
            if introduces:
                grouped.append(self._group(unit, following))
                position += 2
            else:
                grouped.append(unit)
                position += 1

        # Never leave a heading at the end of a chunk: attach it to what follows.
        result: list[_Unit] = []
        for unit in grouped:
            if result and result[-1].kind == "heading":
                result[-1] = self._group(result[-1], unit)
            else:
                result.append(unit)
        return result

    def _pack(self, units: list[_Unit], budget: int) -> list[list[_Unit]]:
        max_budget = self.options.max_tokens
        chunks: list[list[_Unit]] = []
        current: list[_Unit] = []
        current_tokens = 0
        for unit in units:
            if unit.tokens > budget:
                if current:
                    chunks.append(current)
                    current, current_tokens = [], 0
                if _is_atomic(unit) and unit.tokens <= max_budget:
                    chunks.append([unit])
                else:
                    chunks.extend([piece] for piece in self._split_unit(unit, budget))
                continue
            added = unit.tokens + (2 if current else 0)
            if current and current_tokens + added > budget:
                chunks.append(current)
                current, current_tokens, added = [], 0, unit.tokens
            current.append(unit)
            current_tokens += added
        if current:
            chunks.append(current)
        return chunks

    def _split_unit(self, unit: _Unit, budget: int) -> list[_Unit]:
        if unit.kind == "group":
            return self._split_group(unit, budget)
        splitter = {"code": split_code, "table": split_table, "list": split_list}.get(unit.kind, split_text)
        kind = unit.kind if unit.kind in {"code", "table", "list"} else "text"
        return [_Unit(text, self._count(text), kind) for text in splitter(unit.text, budget, self.counter) if text.strip()]

    def _split_group(self, unit: _Unit, budget: int) -> list[_Unit]:
        """Split a heading/lead-in + block group, keeping the lead-in with the first piece of its block."""
        pieces: list[_Unit] = []
        pending: list[_Unit] = []
        for part in unit.parts:
            if part.tokens <= budget:
                pending.append(part)
                continue
            lead: _Unit | None = None
            if pending:
                packed = [self._merge(chunk) for chunk in self._pack(pending, budget)]
                pieces.extend(packed[:-1])
                lead = packed[-1]
                pending = []
            if _is_atomic(part) and part.tokens <= self.options.max_tokens:
                if lead is not None and lead.tokens + 2 + part.tokens <= self.options.max_tokens:
                    pieces.append(self._group(lead, part))
                else:
                    pieces.extend(item for item in (lead, part) if item is not None)
                continue
            reserve = lead.tokens + 2 if lead is not None and lead.tokens + 2 < budget // 2 else 0
            if lead is not None and not reserve:
                pieces.append(lead)
            split = self._split_unit(part, budget - reserve)
            if reserve and split:
                split[0] = self._group(lead, split[0])
            pieces.extend(split)
        if pending:
            pieces.extend(self._merge(chunk) for chunk in self._pack(pending, budget))
        return pieces

    def _overlap(self, previous: list[_Unit]) -> str:
        """Trailing prose of the previous piece, up to overlap_tokens; never repeats code or tables."""
        remaining = self.options.overlap_tokens
        parts: list[str] = []
        flattened = [part for unit in previous for part in (unit.parts or (unit,))]
        for unit in reversed(flattened):
            if unit.kind != "text" or remaining <= 0:
                break
            if unit.tokens <= remaining:
                parts.insert(0, unit.text)
                remaining -= unit.tokens + 2
                continue
            tail = tail_text(unit.text, remaining, self.counter)
            if tail:
                parts.insert(0, tail)
            break
        return _SEPARATOR.join(parts)

    def _group(self, first: _Unit, second: _Unit) -> _Unit:
        parts = (*(first.parts or (first,)), *(second.parts or (second,)))
        text = f"{first.text}{_SEPARATOR}{second.text}"
        return _Unit(text, self._count(text), "group", parts=parts)

    def _merge(self, units: list[_Unit]) -> _Unit:
        if len(units) == 1:
            return units[0]
        text = _SEPARATOR.join(unit.text for unit in units)
        return _Unit(text, self._count(text), "group", parts=tuple(units))

    # --- Undersized chunks ---------------------------------------------------------

    def _merge_small(self, drafts: list[_Draft]) -> list[_Draft]:
        """Fold every chunk below ``min_tokens`` into a neighbour.

        Neighbours under the same top-level heading are preferred; a merge never
        grows a chunk past ``target_tokens + min_tokens`` (or ``max_tokens``).
        """
        drafts = [draft for draft in drafts if draft.content.strip() and not _only_headings(draft.content)]
        limit = min(self.options.target_tokens + self.options.min_tokens, self.options.max_tokens)
        sizes = [self._draft_tokens(draft) for draft in drafts]
        position = 0
        while len(drafts) > 1 and position < len(drafts):
            if sizes[position] >= self.options.min_tokens:
                position += 1
                continue
            neighbours = [index for index in (position - 1, position + 1) if 0 <= index < len(drafts)]
            neighbours.sort(key=lambda index: (not _same_top(drafts[index], drafts[position]), index > position))
            for neighbour in neighbours:
                first, second = sorted((position, neighbour))
                merged = self._combine(drafts[first], drafts[second])
                merged_size = self._draft_tokens(merged)
                if merged_size <= limit:
                    drafts[first:second + 1] = [merged]
                    sizes[first:second + 1] = [merged_size]
                    position = max(0, first - 1)
                    break
            else:
                position += 1
        return drafts

    def _combine(self, first: _Draft, second: _Draft) -> _Draft:
        common = _common_context(first.context, second.context)

        def body(draft: _Draft, drop_overlap: bool) -> str:
            content = draft.content
            if drop_overlap and draft.overlap_text and content.startswith(draft.overlap_text):
                # The overlap repeats the end of `first`, which now sits right before it.
                content = content[len(draft.overlap_text):].lstrip("\n")
            extra = _context_text(draft.context[len(common):])
            return f"{extra}{_SEPARATOR}{content}" if extra else content

        shared = 0
        while shared < min(len(first.path), len(second.path)) and first.path[shared] == second.path[shared]:
            shared += 1
        path = first.path[:shared]
        return _Draft(
            content=f"{body(first, False)}{_SEPARATOR}{body(second, True)}",
            context=common,
            path=path,
            kind=first.kind if first.kind == second.kind else "section",
            overlap_tokens=first.overlap_tokens,
            overlap_text=first.overlap_text,
        )

    def _draft_tokens(self, draft: _Draft) -> int:
        header = _context_text(draft.context)
        return self._count(f"{header}{_SEPARATOR}{draft.content}" if header else draft.content)

    # --- Output --------------------------------------------------------------------

    def _finalize(self, drafts: list[_Draft]) -> list[MarkdownChunk]:
        chunks: list[MarkdownChunk] = []
        for draft in drafts:
            if _only_headings(draft.content):
                continue
            header = _context_text(draft.context)
            text = f"{header}{_SEPARATOR}{draft.content}".strip() if header else draft.content.strip()
            tokens = self._count(text)
            if tokens <= self.options.max_tokens:
                chunks.append(MarkdownChunk(text, draft.path, tokens, draft.kind, draft.overlap_tokens))
                continue
            # Safety net: the hard ceiling always holds.
            for piece in self.counter.split(text, self.options.max_tokens):
                chunks.append(MarkdownChunk(piece, draft.path, self._count(piece), "split"))
        return chunks

    def _budget(self, context: tuple[Section, ...]) -> int:
        header = _context_text(context)
        reserved = self._count(header) + 2 if header else 0
        return max(self.options.target_tokens - reserved, max(1, self.options.target_tokens // 4))

    def _fits_merge(self, content: str, context: tuple[Section, ...]) -> bool:
        header = _context_text(context)
        total = self._count(f"{header}{_SEPARATOR}{content}" if header else content)
        return total <= min(self.options.target_tokens + self.options.min_tokens, self.options.max_tokens)

    def _count(self, text: str) -> int:
        return self.counter.count(text)


def chunk_markdown(
    text: str,
    options: MarkdownChunkingOptions | None = None,
    counter: TokenCounter | None = None,
) -> list[MarkdownChunk]:
    """Convenience wrapper around :class:`MarkdownChunker`."""
    return MarkdownChunker(options, counter).chunk(text)


def _context_text(context: tuple[Section, ...]) -> str:
    return "\n".join(section.heading_line() for section in context if section.level)


def _piece_kind(units: list[_Unit]) -> str:
    """Label a split piece by its dominant structured block: code, table, list, or plain split."""
    kinds = {part.kind for unit in units for part in (unit.parts or (unit,))}
    for kind in ("code", "table", "list"):
        if kind in kinds and len(units) == 1:
            return kind
    return "split"


def _is_atomic(unit: _Unit) -> bool:
    """Code, tables and lists (and groups containing one) may exceed the target up to the maximum.

    A heading or lead-in grouped with plain prose is not atomic: prose is always split at the target.
    """
    parts = unit.parts or (unit,)
    return any(part.kind in {"code", "table", "list"} for part in parts)


def _same_top(first: _Draft, second: _Draft) -> bool:
    return bool(first.path) and bool(second.path) and first.path[0] == second.path[0]


def _common_context(first: tuple[Section, ...], second: tuple[Section, ...]) -> tuple[Section, ...]:
    common: list[Section] = []
    for a, b in zip(first, second):
        if a is not b:
            break
        common.append(a)
    return tuple(common)


def _only_headings(content: str) -> bool:
    lines = [line for line in content.split("\n") if line.strip()]
    return bool(lines) and all(line.lstrip().startswith("#") for line in lines)
