"""Last-resort splitters for single blocks larger than the token budget.

Each splitter keeps the block valid Markdown where possible: code pieces are
re-fenced, table pieces repeat the header row, list pieces break between items.
Prose falls back from sentences to words to raw token windows.
"""

from __future__ import annotations

import re

from modules.chunking.markdown.tokens import TokenCounter

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?;:])\s+|\n+")
_FENCE_OPEN = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_TABLE_DELIMITER = re.compile(r"^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)*\|?\s*$")
_LIST_ITEM = re.compile(r"^(\s*)([-*+]|\d{1,9}[.)])(\s+|$)")


def pack(pieces: list[str], budget: int, counter: TokenCounter, separator: str) -> list[str]:
    """Greedily join pieces into groups of at most ``budget`` tokens; oversized pieces stand alone."""
    groups: list[str] = []
    current: list[str] = []
    current_tokens = 0
    separator_tokens = counter.count(separator) if separator else 0
    for piece in pieces:
        tokens = counter.count(piece)
        extra = tokens + (separator_tokens if current else 0)
        if current and current_tokens + extra > budget:
            groups.append(separator.join(current))
            current, current_tokens = [], 0
            extra = tokens
        current.append(piece)
        current_tokens += extra
    if current:
        groups.append(separator.join(current))
    return groups


def split_text(text: str, budget: int, counter: TokenCounter) -> list[str]:
    """Split prose by sentences, then words, then token windows."""
    text = text.strip()
    if not text:
        return []
    if counter.count(text) <= budget:
        return [text]
    sentences = [part for part in _SENTENCE_BOUNDARY.split(text) if part.strip()]
    if len(sentences) > 1:
        return [piece for group in pack(sentences, budget, counter, " ") for piece in split_text_words(group, budget, counter)]
    return split_text_words(text, budget, counter)


def split_text_words(text: str, budget: int, counter: TokenCounter) -> list[str]:
    if counter.count(text) <= budget:
        return [text]
    words = text.split()
    if len(words) > 1:
        result: list[str] = []
        for group in pack(words, budget, counter, " "):
            result.extend([group] if counter.count(group) <= budget else counter.split(group, budget))
        return result
    return counter.split(text, budget)


def split_code(text: str, budget: int, counter: TokenCounter) -> list[str]:
    """Split a code block by lines, re-fencing every piece."""
    lines = text.split("\n")
    match = _FENCE_OPEN.match(lines[0]) if lines else None
    if not match:
        return _pack_lines(lines, budget, counter, "", "")
    opener = lines[0]
    fence = match.group(1)
    body = lines[1:]
    closer = fence
    if body and body[-1].strip().startswith(fence[0] * 3):
        closer = body[-1]
        body = body[:-1]
    return _pack_lines(body, budget, counter, opener, closer)


def split_table(text: str, budget: int, counter: TokenCounter) -> list[str]:
    """Split table rows into pieces that each repeat the header and delimiter rows."""
    lines = [line for line in text.split("\n") if line.strip()]
    if len(lines) >= 2 and _TABLE_DELIMITER.match(lines[1]):
        header, rows = lines[:2], lines[2:]
    else:
        header, rows = [], lines
    header_text = "\n".join(header)
    row_budget = max(1, budget - counter.count(header_text) - 1)
    pieces: list[str] = []
    for group in pack(rows, row_budget, counter, "\n"):
        if counter.count(group) > row_budget:
            pieces.extend(split_text_words(group, budget, counter))
        else:
            pieces.append(f"{header_text}\n{group}" if header_text else group)
    return pieces or [header_text]


def split_list(text: str, budget: int, counter: TokenCounter) -> list[str]:
    """Split a list between top-level items; oversized items fall back to prose splitting."""
    lines = text.split("\n")
    first = _LIST_ITEM.match(lines[0]) if lines else None
    base_indent = len(first.group(1)) if first else 0
    items: list[list[str]] = []
    for line in lines:
        marker = _LIST_ITEM.match(line)
        if marker and len(marker.group(1)) <= base_indent or not items:
            items.append([line])
        else:
            items[-1].append(line)
    pieces: list[str] = []
    for group in pack(["\n".join(item) for item in items], budget, counter, "\n"):
        pieces.extend([group] if counter.count(group) <= budget else split_text(group, budget, counter))
    return pieces


def tail_text(text: str, max_tokens: int, counter: TokenCounter) -> str:
    """Trailing sentences (or words) of ``text`` within ``max_tokens``, for chunk overlap."""
    if max_tokens < 1 or not text.strip():
        return ""
    if counter.count(text) <= max_tokens:
        return text.strip()
    for units, separator in ((_SENTENCE_BOUNDARY.split(text), " "), (text.split(), " ")):
        units = [unit for unit in units if unit.strip()]
        selected: list[str] = []
        for unit in reversed(units):
            candidate = separator.join([unit, *selected])
            if counter.count(candidate) > max_tokens:
                break
            selected.insert(0, unit)
        if selected:
            return separator.join(selected)
    return ""


def _pack_lines(lines: list[str], budget: int, counter: TokenCounter, opener: str, closer: str) -> list[str]:
    wrapper_tokens = counter.count(f"{opener}\n\n{closer}") if opener else 0
    line_budget = max(1, budget - wrapper_tokens)
    expanded: list[str] = []
    for line in lines:
        expanded.extend([line] if counter.count(line) <= line_budget else counter.split(line, line_budget))
    groups = pack(expanded, line_budget, counter, "\n") or [""]
    return [f"{opener}\n{group}\n{closer}" if opener else group for group in groups]
