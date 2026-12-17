"""BM25-style sparse vectors for keyword retrieval in Qdrant.

Documents are encoded with BM25 term-frequency saturation and length
normalization. Queries are encoded as unit weights per unique term. The IDF
part of BM25 is applied by Qdrant itself (sparse vector ``modifier: idf``), so
it always reflects the current collection without re-encoding documents.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)
_MAX_TOKEN_LENGTH = 40

# Small English stopword list: high-frequency words that only add noise to keyword scoring.
_STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have
    having he her here hers herself him himself his how i if in into is it its itself just me more most
    my myself no nor not now of off on once only or other our ours ourselves out over own same she should
    so some such than that the their theirs them themselves then there these they this those through to
    too under until up very was we were what when where which while who whom why will with would you your
    yours yourself yourselves
    """.split()
)


@dataclass(frozen=True)
class SparseVector:
    """Sorted, unique term indices with their weights."""

    indices: tuple[int, ...]
    values: tuple[float, ...]

    @property
    def is_empty(self) -> bool:
        return not self.indices

    def to_qdrant(self) -> dict[str, list[int] | list[float]]:
        return {"indices": list(self.indices), "values": list(self.values)}


class BM25SparseEncoder:
    """Encode text into hashed-term sparse vectors for Qdrant keyword search."""

    def __init__(self, *, k1: float = 1.2, b: float = 0.75, avg_document_length: float = 256.0) -> None:
        if k1 <= 0 or not 0 <= b <= 1 or avg_document_length <= 0:
            raise ValueError("Invalid BM25 parameters")
        self._k1 = k1
        self._b = b
        self._avg_document_length = avg_document_length

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Lowercase word tokens without stopwords or single non-digit characters."""
        tokens: list[str] = []
        for token in _TOKEN_PATTERN.findall((text or "").lower()):
            token = token.strip("_")
            if not token or token in _STOPWORDS:
                continue
            if len(token) == 1 and not token.isdigit():
                continue
            tokens.append(token[:_MAX_TOKEN_LENGTH])
        return tokens

    @staticmethod
    def term_index(token: str) -> int:
        """Stable 32-bit term index; Qdrant sparse indices are unsigned 32-bit integers."""
        return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "big")

    def encode_document(self, text: str) -> SparseVector:
        """BM25 term weights (without IDF) for one indexed chunk."""
        tokens = self.tokenize(text)
        if not tokens:
            return SparseVector((), ())
        length_norm = 1 - self._b + self._b * (len(tokens) / self._avg_document_length)
        weights: dict[int, float] = {}
        for token, frequency in Counter(tokens).items():
            weight = frequency * (self._k1 + 1) / (frequency + self._k1 * length_norm)
            index = self.term_index(token)
            weights[index] = weights.get(index, 0.0) + weight
        return self._to_vector(weights)

    def encode_query(self, text: str) -> SparseVector:
        """Unit weight per unique query term; Qdrant multiplies in the IDF."""
        weights = {self.term_index(token): 1.0 for token in set(self.tokenize(text))}
        return self._to_vector(weights)

    @staticmethod
    def _to_vector(weights: dict[int, float]) -> SparseVector:
        indices = tuple(sorted(weights))
        return SparseVector(indices=indices, values=tuple(weights[index] for index in indices))
