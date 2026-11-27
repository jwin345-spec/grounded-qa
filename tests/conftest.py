from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from grounded_qa.index import Index
from grounded_qa.llm import AnswerPayload, ModelResult
from grounded_qa.retrieval import ScoredChunk

CORPUS = Path(__file__).resolve().parent.parent / "examples" / "orbit-docs"
GOLDEN = CORPUS.parent / "golden.yaml"


@pytest.fixture
def corpus() -> Path:
    return CORPUS


@pytest.fixture
def index(tmp_path: Path) -> Index:
    idx = Index(tmp_path / "index.db")
    idx.ingest_directory(CORPUS)
    return idx


class FakeModel:
    """AnswerModel that cites the top retrieved chunk, or returns a scripted payload."""

    model = "fake-model"

    def __init__(self, payload: AnswerPayload | None = None) -> None:
        self.payload = payload
        self.calls: list[tuple[str, list[str]]] = []

    def generate(self, question: str, sources: Sequence[ScoredChunk]) -> ModelResult:
        self.calls.append((question, [s.chunk.chunk_id for s in sources]))
        payload = self.payload
        if payload is None:
            top = sources[0].chunk.chunk_id
            payload = AnswerPayload(
                answer=f"From the docs [{top}].", cited_chunk_ids=[top], insufficient_context=False
            )
        return ModelResult(payload, self.model, "end_turn", 10, 5)


@pytest.fixture
def fake_model() -> FakeModel:
    return FakeModel()
