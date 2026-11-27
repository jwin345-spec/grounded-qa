from __future__ import annotations

from grounded_qa.index import Chunk
from grounded_qa.llm import AnswerPayload
from grounded_qa.pipeline import (
    cited_ids,
    format_answer,
    ground,
    rewrite_markers,
    validate_citations,
)
from grounded_qa.retrieval import ScoredChunk

A = "c" + "a" * 10
B = "c" + "b" * 10
GHOST = "c" + "f" * 10


def _retrieved() -> list[ScoredChunk]:
    return [
        ScoredChunk(Chunk(A, "retries.md", 0, "Retries", 10, 90, "text a"), 3.2, 1),
        ScoredChunk(Chunk(B, "scheduling.md", 2, "", 0, 50, "text b"), 1.1, 2),
    ]


def test_cited_ids_merges_field_and_inline_markers() -> None:
    payload = AnswerPayload(
        answer=f"One [{B}]. Two [{A}, {GHOST}].",
        cited_chunk_ids=[A],
        insufficient_context=False,
    )
    assert cited_ids(payload) == [A, B, GHOST]


def test_hallucinated_citations_are_dropped() -> None:
    payload = AnswerPayload(
        answer=f"Fact [{A}]. Invented [{GHOST}].",
        cited_chunk_ids=[A, GHOST, "not-an-id"],
        insufficient_context=False,
    )
    citations, dropped = validate_citations(payload, _retrieved())
    assert [c.chunk_id for c in citations] == [A]
    assert citations[0].path == "retries.md"
    assert (citations[0].start, citations[0].end) == (10, 90)
    assert dropped == [GHOST, "not-an-id"]


def test_markers_are_numbered_and_invalid_ones_removed() -> None:
    payload = AnswerPayload(
        answer=f"First [{B}]. Second [{A}; {B}]. Third [{GHOST}].",
        cited_chunk_ids=[],
        insufficient_context=False,
    )
    citations, _ = validate_citations(payload, _retrieved())
    assert [c.chunk_id for c in citations] == [B, A]
    assert rewrite_markers(payload.answer, citations) == "First [1]. Second [1, 2]. Third."


def test_status_answered() -> None:
    payload = AnswerPayload(answer=f"Yes [{A}].", cited_chunk_ids=[A], insufficient_context=False)
    result = ground("q", payload, _retrieved())
    assert result.status == "answered"
    assert result.answer == "Yes [1]."
    rendered = format_answer(result)
    assert "[1] retries.md § Retries (chars 10-90)" in rendered


def test_answer_with_only_invalid_citations_is_unsupported() -> None:
    payload = AnswerPayload(
        answer=f"Confident claim [{GHOST}].", cited_chunk_ids=[GHOST], insufficient_context=False
    )
    result = ground("q", payload, _retrieved())
    assert result.status == "unsupported"
    assert result.citations == []
    assert result.dropped_citations == [GHOST]
    rendered = format_answer(result)
    assert "WARNING" in rendered
    assert GHOST in rendered


def test_insufficient_context_flag_wins() -> None:
    payload = AnswerPayload(
        answer="The documents do not cover Slack notifications.",
        cited_chunk_ids=[],
        insufficient_context=True,
    )
    result = ground("q", payload, _retrieved())
    assert result.status == "insufficient_context"
    assert result.insufficient_context
    assert result.to_dict()["insufficient_context"] is True
    assert "don't contain enough information" in format_answer(result)


def test_citation_label_without_heading() -> None:
    payload = AnswerPayload(answer=f"x [{B}]", cited_chunk_ids=[B], insufficient_context=False)
    result = ground("q", payload, _retrieved())
    assert result.citations[0].label() == "[1] scheduling.md (chars 0-50)"
