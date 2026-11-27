"""Retrieval interfaces and the BM25 (SQLite FTS5) implementation.

Anything that implements :class:`Retriever` can feed the answer pipeline, so an
embedding-based or hybrid retriever can be added later without touching the rest of the
code. A :class:`Reranker` can reorder a larger candidate set from any retriever.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from grounded_qa.index import Chunk, Index

# Kept deliberately small: BM25 already down-weights common terms. These are dropped only
# so that question phrasing ("how do I ...") does not dominate short queries.
_STOPWORDS = """
    a an and are as at be but by can could do does did for from has have how i if in into
    is it its me my of on or our should so than that the their them then there these this
    to was we were what when where which who why will with would you your
"""
STOPWORDS = frozenset(_STOPWORDS.split())
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    rank: int


class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]: ...


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        """Return candidates in a new order (and optionally with new scores)."""
        ...


def query_terms(query: str) -> list[str]:
    """Lower-cased content terms of a natural-language query, de-duplicated, in order."""
    seen: dict[str, None] = {}
    for token in _TOKEN_RE.findall(query.lower()):
        if token not in STOPWORDS:
            seen.setdefault(token, None)
    return list(seen)


def to_match_expression(query: str) -> str | None:
    """Turn free text into a safe FTS5 expression: quoted terms joined with OR.

    Quoting every term means user input can never be parsed as FTS5 syntax
    (``NEAR``, ``*``, column filters, unbalanced quotes), and OR lets BM25 rank partial
    matches instead of requiring every word to appear.
    """
    terms = query_terms(query)
    if not terms:
        return None
    return " OR ".join(f'"{t}"' for t in terms)


class Bm25Retriever:
    def __init__(self, index: Index) -> None:
        self.index = index

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        expr = to_match_expression(query)
        if expr is None or k <= 0:
            return []
        hits = self.index.search_fts(expr, k)
        return [ScoredChunk(chunk, score, rank) for rank, (chunk, score) in enumerate(hits, 1)]


class RerankingRetriever:
    """Fetch ``k * candidate_multiplier`` candidates, rerank them, keep the top ``k``."""

    def __init__(self, base: Retriever, reranker: Reranker, candidate_multiplier: int = 4) -> None:
        self.base = base
        self.reranker = reranker
        self.candidate_multiplier = max(1, candidate_multiplier)

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        candidates = self.base.retrieve(query, k * self.candidate_multiplier)
        ordered = self.reranker.rerank(query, candidates)[:k]
        return [ScoredChunk(s.chunk, s.score, rank) for rank, s in enumerate(ordered, 1)]
