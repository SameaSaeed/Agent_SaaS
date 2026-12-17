"""Token counting for chunk sizing.

The default counter uses tiktoken (``cl100k_base``). It approximates most
embedding/LLM tokenizers closely enough for sizing; exact counts depend on the
model's own tokenizer. If tiktoken or its encoding file is unavailable, a
character-based estimate is used so chunking never fails outright.
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from typing import Protocol

logger = logging.getLogger(__name__)


class TokenCounter(Protocol):
    """Count tokens and hard-split text by token budget."""

    name: str

    def count(self, text: str) -> int: ...

    def split(self, text: str, max_tokens: int) -> list[str]: ...


class TiktokenCounter:
    """Exact counts for a tiktoken encoding."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        import tiktoken

        self._encoding = tiktoken.get_encoding(encoding_name)
        self.name = f"tiktoken:{encoding_name}"

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encoding.encode(text, disallowed_special=()))

    def split(self, text: str, max_tokens: int) -> list[str]:
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        ids = self._encoding.encode(text, disallowed_special=())
        return [self._encoding.decode(ids[start:start + max_tokens]) for start in range(0, len(ids), max_tokens)]


class ApproximateTokenCounter:
    """Fallback estimate of about four characters per token."""

    def __init__(self, chars_per_token: float = 4.0) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self._chars_per_token = chars_per_token
        self.name = "approximate"

    def count(self, text: str) -> int:
        return math.ceil(len(text) / self._chars_per_token) if text else 0

    def split(self, text: str, max_tokens: int) -> list[str]:
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        size = max(1, int(max_tokens * self._chars_per_token))
        return [text[start:start + size] for start in range(0, len(text), size)]


@lru_cache(maxsize=8)
def get_token_counter(encoding_name: str = "cl100k_base") -> TokenCounter:
    """Return a cached counter; falls back to the estimate if tiktoken cannot load."""
    try:
        return TiktokenCounter(encoding_name)
    except Exception:
        logger.warning(
            "tiktoken encoding unavailable; using approximate token counts",
            extra={"encoding": encoding_name},
            exc_info=True,
        )
        return ApproximateTokenCounter()
