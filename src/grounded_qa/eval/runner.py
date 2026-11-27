"""Run a golden set against the retriever and, optionally, the full answer pipeline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from grounded_qa.eval.golden import GoldenCase
from grounded_qa.eval.metrics import (
    citation_precision,
    facts_found,
    mean,
    recall_at_k,
    reciprocal_rank,
)
from grounded_qa.llm import ModelError
from grounded_qa.pipeline import QAService
from grounded_qa.retrieval import Retriever


@dataclass
class RetrievalResult:
    retrieved_paths: list[str]
    recall: float | None = None
    reciprocal_rank: float | None = None
    """None for expect_insufficient cases: there is nothing to retrieve."""


@dataclass
class AnswerResult:
    status: str | None = None
    refusal_correct: bool | None = None
    cited_paths: list[str] = field(default_factory=list)
    citation_precision: float | None = None
    facts: dict[str, bool] = field(default_factory=dict)
    dropped_citations: int = 0
    answer: str | None = None
    error: str | None = None


@dataclass
class CaseResult:
    id: str
    question: str
    expect_insufficient: bool
    expected_sources: list[str]
    retrieval: RetrievalResult
    grading: AnswerResult | None = None


@dataclass
class EvalReport:
    k: int
    cases: list[CaseResult]
    graded: bool
    model: str | None = None

    def retrieval_summary(self) -> dict[str, Any]:
        answerable = [c for c in self.cases if not c.expect_insufficient]
        recalls = [c.retrieval.recall for c in answerable if c.retrieval.recall is not None]
        rrs = [
            c.retrieval.reciprocal_rank
            for c in answerable
            if c.retrieval.reciprocal_rank is not None
        ]
        return {
            "answerable_cases": len(answerable),
            f"recall@{self.k}": _round(mean(recalls)),
            f"hit@{self.k}": _round(mean([1.0 if rr > 0 else 0.0 for rr in rrs])),
            "mrr": _round(mean(rrs)),
        }

    def answer_summary(self) -> dict[str, Any] | None:
        if not self.graded:
            return None
        graded = [c for c in self.cases if c.grading is not None and c.grading.error is None]
        answerable = [c for c in graded if not c.expect_insufficient]
        unanswerable = [c for c in graded if c.expect_insufficient]
        precisions = [
            c.grading.citation_precision
            for c in answerable
            if c.grading is not None and c.grading.citation_precision is not None
        ]
        fact_checks = [
            ok for c in answerable if c.grading is not None for ok in c.grading.facts.values()
        ]
        return {
            "graded_cases": len(graded),
            "errors": sum(1 for c in self.cases if c.grading and c.grading.error),
            "refusal_accuracy": _round(
                mean([1.0 if c.grading and c.grading.refusal_correct else 0.0 for c in graded])
            ),
            "answered_when_expected": _rate(answerable, lambda c: c.status == "answered"),
            "refused_when_expected": _rate(
                unanswerable, lambda c: c.status == "insufficient_context"
            ),
            "citation_precision": _round(mean(precisions)),
            "fact_recall": _round(mean([1.0 if ok else 0.0 for ok in fact_checks])),
            "dropped_citations": sum(c.grading.dropped_citations for c in graded if c.grading),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "model": self.model,
            "retrieval": self.retrieval_summary(),
            "answers": self.answer_summary(),
            "cases": [asdict(c) for c in self.cases],
        }


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def _rate(cases: list[CaseResult], pred: Callable[[AnswerResult], bool]) -> float | None:
    if not cases:
        return None
    return _round(sum(1 for c in cases if c.grading and pred(c.grading)) / len(cases))


def run_eval(
    cases: list[GoldenCase],
    retriever: Retriever,
    *,
    k: int = 5,
    service: QAService | None = None,
) -> EvalReport:
    """Score retrieval for every case; when ``service`` is given, also grade its answers."""
    results: list[CaseResult] = []
    for case in cases:
        paths = [s.chunk.path for s in retriever.retrieve(case.question, k)]
        retrieval = RetrievalResult(retrieved_paths=paths)
        if not case.expect_insufficient:
            retrieval.recall = recall_at_k(paths, case.expected_sources, k)
            retrieval.reciprocal_rank = reciprocal_rank(paths, case.expected_sources, k)
        result = CaseResult(
            id=case.id,
            question=case.question,
            expect_insufficient=case.expect_insufficient,
            expected_sources=case.expected_sources,
            retrieval=retrieval,
        )
        if service is not None:
            result.grading = _grade(case, service, k)
        results.append(result)
    model = getattr(service.model, "model", None) if service is not None else None
    return EvalReport(k=k, cases=results, graded=service is not None, model=model)


def _grade(case: GoldenCase, service: QAService, k: int) -> AnswerResult:
    try:
        answer = service.ask(case.question, k=k)
    except ModelError as exc:
        return AnswerResult(error=f"{type(exc).__name__}: {exc}")
    cited = [c.path for c in answer.citations]
    refused = answer.status == "insufficient_context"
    graded = AnswerResult(
        status=answer.status,
        refusal_correct=refused == case.expect_insufficient,
        cited_paths=cited,
        dropped_citations=len(answer.dropped_citations),
        answer=answer.answer,
    )
    if not case.expect_insufficient:
        graded.citation_precision = citation_precision(cited, case.expected_sources)
        graded.facts = dict(
            zip(case.must_include, facts_found(answer.answer, case.must_include), strict=True)
        )
    return graded


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    cells = [headers, *[[_fmt(v) for v in row] for row in rows]]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(r, widths, strict=True)) for r in cells]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(line.rstrip() for line in lines)


def format_summary(report: EvalReport) -> str:
    k = report.k
    rows = []
    for c in report.cases:
        r = c.retrieval
        top = r.retrieved_paths[0] if r.retrieved_paths else "-"
        row: list[Any] = [
            c.id,
            "insufficient" if c.expect_insufficient else ",".join(c.expected_sources),
            r.recall,
            r.reciprocal_rank,
            top,
        ]
        if report.graded:
            g = c.grading
            row += [
                (g.error and "error") or g.status if g else "-",
                g.refusal_correct if g else None,
                g.citation_precision if g else None,
            ]
        rows.append(row)
    headers = ["case", "expected", f"recall@{k}", "rr", "top-1 source"]
    if report.graded:
        headers += ["status", "refusal ok", "cite prec"]

    out = [_table(headers, rows), ""]
    retrieval = report.retrieval_summary()
    out.append(f"Retrieval (k={k}, {retrieval['answerable_cases']} answerable cases)")
    out.append(
        _table(
            ["metric", "value"],
            [[key, v] for key, v in retrieval.items() if key != "answerable_cases"],
        )
    )
    answers = report.answer_summary()
    if answers is not None:
        out += ["", f"Answers (model: {report.model})"]
        out.append(_table(["metric", "value"], [[key, v] for key, v in answers.items()]))
    else:
        out += ["", "Answer grading skipped (run with --grade to call the model)."]
    return "\n".join(out)
