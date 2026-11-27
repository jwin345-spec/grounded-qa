from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from conftest import GOLDEN, FakeModel
from grounded_qa.eval import load_golden_set, run_eval
from grounded_qa.eval.metrics import citation_precision, facts_found, recall_at_k, reciprocal_rank
from grounded_qa.eval.runner import format_summary
from grounded_qa.index import Index
from grounded_qa.llm import AnswerPayload, ModelResult, TransientModelError
from grounded_qa.pipeline import QAService
from grounded_qa.retrieval import Bm25Retriever, ScoredChunk


def test_recall_and_reciprocal_rank() -> None:
    paths = ["a.md", "b.md", "a.md", "c.md"]
    assert recall_at_k(paths, ["a.md", "c.md"], 2) == 0.5
    assert recall_at_k(paths, ["a.md", "c.md"], 4) == 1.0
    assert recall_at_k(paths, ["z.md"], 4) == 0.0
    assert reciprocal_rank(paths, ["b.md"], 4) == 0.5
    assert reciprocal_rank(paths, ["c.md"], 3) == 0.0
    assert reciprocal_rank(paths, ["c.md", "a.md"], 4) == 1.0
    with pytest.raises(ValueError):
        recall_at_k(paths, [], 3)


def test_citation_precision_and_facts() -> None:
    assert citation_precision([], ["a.md"]) is None
    assert citation_precision(["a.md", "b.md"], ["a.md"]) == 0.5
    assert facts_found("Default is  24 Hours.", ["24 hours", "UTC"]) == [True, False]


def test_golden_yaml_and_jsonl(tmp_path: Path) -> None:
    cases = load_golden_set(GOLDEN)
    assert len(cases) >= 20
    assert any(c.expect_insufficient for c in cases)

    jsonl = tmp_path / "g.jsonl"
    jsonl.write_text(
        '{"id": "a", "question": "q?", "expected_sources": ["x.md"]}\n\n'
        '{"id": "b", "question": "r?", "expect_insufficient": true}\n',
        encoding="utf-8",
    )
    loaded = load_golden_set(jsonl)
    assert [c.id for c in loaded] == ["a", "b"]
    assert loaded[1].expect_insufficient


@pytest.mark.parametrize(
    "case",
    [
        {"id": "x", "question": "q?"},
        {"id": "x", "question": "q?", "expect_insufficient": True, "expected_sources": ["a.md"]},
        {"id": "x", "question": "q?", "expected_sources": ["a.md"], "typo_field": 1},
    ],
)
def test_invalid_cases_are_rejected(tmp_path: Path, case: dict[str, object]) -> None:
    path = tmp_path / "g.jsonl"
    path.write_text(json.dumps(case) + "\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_golden_set(path)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "g.yaml"
    path.write_text(
        "- {id: a, question: q, expect_insufficient: true}\n"
        "- {id: a, question: r, expect_insufficient: true}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_golden_set(path)


def test_offline_eval_on_sample_corpus(index: Index) -> None:
    cases = load_golden_set(GOLDEN)
    report = run_eval(cases, Bm25Retriever(index), k=5)
    summary = report.retrieval_summary()
    assert summary["answerable_cases"] == sum(1 for c in cases if not c.expect_insufficient)
    # A floor, not a target: catches regressions in chunking or retrieval.
    assert summary["recall@5"] >= 0.8
    assert summary["mrr"] >= 0.8
    assert report.answer_summary() is None
    text = format_summary(report)
    assert "recall@5" in text
    assert "--grade" in text
    json.dumps(report.to_dict())


class ScriptedModel(FakeModel):
    """Refuses when the question mentions words from a list, else cites the top chunk."""

    def __init__(self, refuse_on: Sequence[str], fail_on: str = "") -> None:
        super().__init__()
        self.refuse_on = refuse_on
        self.fail_on = fail_on

    def generate(self, question: str, sources: Sequence[ScoredChunk]) -> ModelResult:
        if self.fail_on and self.fail_on in question:
            raise TransientModelError("overloaded")
        if any(word in question for word in self.refuse_on):
            payload = AnswerPayload(
                answer="Not covered.", cited_chunk_ids=[], insufficient_context=True
            )
            return ModelResult(payload, self.model, "end_turn", 1, 1)
        return super().generate(question, sources)


def test_graded_eval(index: Index) -> None:
    cases = [
        c
        for c in load_golden_set(GOLDEN)
        if c.id
        in {
            "worker-join-token-expiry",
            "misfire-default",
            "no-slack-alerts",
            "no-pricing",
        }
    ]
    model = ScriptedModel(refuse_on=["Slack"], fail_on="misfire")
    report = run_eval(
        cases, Bm25Retriever(index), k=5, service=QAService(Bm25Retriever(index), model)
    )
    by_id = {c.id: c for c in report.cases}

    token = by_id["worker-join-token-expiry"].grading
    assert token is not None
    assert token.status == "answered"
    assert token.refusal_correct is True
    assert token.citation_precision == 1.0
    assert token.facts == {"24 hours": False}  # the fake answer doesn't contain the fact

    slack = by_id["no-slack-alerts"].grading
    assert slack is not None and slack.refusal_correct is True

    pricing = by_id["no-pricing"].grading
    assert pricing is not None
    assert pricing.status == "answered"  # the scripted model wrongly answers
    assert pricing.refusal_correct is False

    misfire = by_id["misfire-default"].grading
    assert misfire is not None and misfire.error is not None

    summary = report.answer_summary()
    assert summary is not None
    assert summary["graded_cases"] == 3
    assert summary["errors"] == 1
    assert summary["refusal_accuracy"] == pytest.approx(0.667, abs=1e-3)
    assert summary["answered_when_expected"] == 1.0
    assert summary["refused_when_expected"] == 0.5
    assert summary["fact_recall"] == 0.0
    assert report.model == "fake-model"
    assert "refusal ok" in format_summary(report)
