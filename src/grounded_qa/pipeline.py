"""Retrieve, ask the model, then check its citations before anything is shown.

The model is told to cite only the chunk ids it was given, but that is a request, not a
guarantee. :func:`validate_citations` compares every cited id (from the structured
``cited_chunk_ids`` field and from inline ``[id]`` markers) with the set that was
actually retrieved. Ids that were not retrieved are dropped and reported. An answer that
claims to be grounded but has no valid citation left is marked ``unsupported``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from grounded_qa.llm import AnswerModel, AnswerPayload
from grounded_qa.retrieval import Retriever, ScoredChunk

Status = Literal["answered", "insufficient_context", "unsupported"]

_ID = r"c[0-9a-f]{10}"
_MARKER_RE = re.compile(rf"\[\s*({_ID}(?:\s*[,;]\s*{_ID})*)\s*\]")
_ID_RE = re.compile(_ID)

NO_MATCH_MESSAGE = "No passages in the indexed documents match this question."


@dataclass(frozen=True)
class Citation:
    number: int
    chunk_id: str
    path: str
    heading: str
    start: int
    end: int

    def label(self) -> str:
        where = f"{self.path} § {self.heading}" if self.heading else self.path
        return f"[{self.number}] {where} (chars {self.start}-{self.end})"


@dataclass
class GroundedAnswer:
    question: str
    status: Status
    answer: str
    """Answer text with inline citations rewritten to ``[1]``, ``[2]``, ..."""
    citations: list[Citation]
    dropped_citations: list[str]
    """Ids the model cited that were not among the retrieved chunks."""
    retrieved: list[ScoredChunk]
    model: str | None = None
    usage: dict[str, int] = field(default_factory=dict)

    @property
    def insufficient_context(self) -> bool:
        return self.status == "insufficient_context"

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "status": self.status,
            "insufficient_context": self.insufficient_context,
            "answer": self.answer,
            "citations": [
                {
                    "number": c.number,
                    "chunk_id": c.chunk_id,
                    "path": c.path,
                    "heading": c.heading,
                    "start": c.start,
                    "end": c.end,
                }
                for c in self.citations
            ],
            "dropped_citations": self.dropped_citations,
            "retrieved": [
                {
                    "rank": s.rank,
                    "chunk_id": s.chunk.chunk_id,
                    "path": s.chunk.path,
                    "heading": s.chunk.heading,
                    "score": round(s.score, 4),
                }
                for s in self.retrieved
            ],
            "model": self.model,
            "usage": self.usage,
        }


def cited_ids(payload: AnswerPayload) -> list[str]:
    """Every id the model cited, structured field first, then inline markers; de-duplicated."""
    ordered: dict[str, None] = {}
    for cid in payload.cited_chunk_ids:
        ordered.setdefault(cid.strip(), None)
    for marker in _MARKER_RE.finditer(payload.answer):
        for cid in _ID_RE.findall(marker.group(1)):
            ordered.setdefault(cid, None)
    return [c for c in ordered if c]


def validate_citations(
    payload: AnswerPayload, retrieved: list[ScoredChunk]
) -> tuple[list[Citation], list[str]]:
    """Split the model's citations into ones that were retrieved and ones that were not."""
    by_id = {s.chunk.chunk_id: s.chunk for s in retrieved}
    valid: list[Citation] = []
    dropped: list[str] = []
    for cid in cited_ids(payload):
        chunk = by_id.get(cid)
        if chunk is None:
            dropped.append(cid)
            continue
        valid.append(
            Citation(len(valid) + 1, cid, chunk.path, chunk.heading, chunk.start, chunk.end)
        )
    return valid, dropped


def rewrite_markers(answer: str, citations: list[Citation]) -> str:
    """Replace ``[chunk_id]`` markers with ``[n]``; markers for invalid ids are removed."""
    numbers = {c.chunk_id: c.number for c in citations}

    def sub(match: re.Match[str]) -> str:
        nums = sorted({numbers[c] for c in _ID_RE.findall(match.group(1)) if c in numbers})
        return "[" + ", ".join(str(n) for n in nums) + "]" if nums else ""

    text = _MARKER_RE.sub(sub, answer)
    return re.sub(r"[ \t]+([.,;:])", r"\1", text).strip()


def ground(question: str, payload: AnswerPayload, retrieved: list[ScoredChunk]) -> GroundedAnswer:
    citations, dropped = validate_citations(payload, retrieved)
    status: Status
    if payload.insufficient_context:
        status = "insufficient_context"
    elif not citations:
        status = "unsupported"
    else:
        status = "answered"
    return GroundedAnswer(
        question=question,
        status=status,
        answer=rewrite_markers(payload.answer, citations),
        citations=citations,
        dropped_citations=dropped,
        retrieved=retrieved,
    )


class QAService:
    def __init__(self, retriever: Retriever, model: AnswerModel, top_k: int = 6) -> None:
        self.retriever = retriever
        self.model = model
        self.top_k = top_k

    def ask(self, question: str, k: int | None = None) -> GroundedAnswer:
        retrieved = self.retriever.retrieve(question, k or self.top_k)
        if not retrieved:
            # Nothing to ground an answer in: don't spend a model call on it.
            return GroundedAnswer(
                question=question,
                status="insufficient_context",
                answer=NO_MATCH_MESSAGE,
                citations=[],
                dropped_citations=[],
                retrieved=[],
            )
        result = self.model.generate(question, retrieved)
        grounded = ground(question, result.payload, retrieved)
        grounded.model = result.model
        grounded.usage = {
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
        }
        return grounded


def format_answer(answer: GroundedAnswer) -> str:
    """Human-readable rendering for the CLI."""
    lines = [answer.answer, ""]
    if answer.status == "insufficient_context":
        lines.insert(0, "The documents don't contain enough information to answer this.\n")
    elif answer.status == "unsupported":
        lines.insert(
            0, "WARNING: the model's answer has no valid citations; treat it as unverified.\n"
        )
    if answer.citations:
        lines.append("Sources:")
        lines.extend(f"  {c.label()}" for c in answer.citations)
    if answer.dropped_citations:
        lines.append(
            "Dropped citations (not in the retrieved set): " + ", ".join(answer.dropped_citations)
        )
    return "\n".join(lines).rstrip()
