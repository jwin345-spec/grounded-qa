"""Metric functions. Sources are compared by document path; ranks are 1-based."""

from __future__ import annotations

import re
from collections.abc import Sequence


def recall_at_k(retrieved_paths: Sequence[str], expected: Sequence[str], k: int) -> float:
    """Fraction of expected documents that appear among the first ``k`` retrieved chunks."""
    if not expected:
        raise ValueError("recall needs at least one expected source")
    top = set(retrieved_paths[:k])
    return sum(1 for e in set(expected) if e in top) / len(set(expected))


def reciprocal_rank(retrieved_paths: Sequence[str], expected: Sequence[str], k: int) -> float:
    """1 / rank of the first retrieved chunk from an expected document (0 if none in top k)."""
    wanted = set(expected)
    for rank, path in enumerate(retrieved_paths[:k], 1):
        if path in wanted:
            return 1.0 / rank
    return 0.0


def citation_precision(cited_paths: Sequence[str], expected: Sequence[str]) -> float | None:
    """Fraction of citations that point at an expected document; None when nothing was cited."""
    if not cited_paths:
        return None
    wanted = set(expected)
    return sum(1 for p in cited_paths if p in wanted) / len(cited_paths)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def facts_found(answer: str, facts: Sequence[str]) -> list[bool]:
    """Case- and whitespace-insensitive substring check for each required fact."""
    body = _normalize(answer)
    return [_normalize(f) in body for f in facts]


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None
