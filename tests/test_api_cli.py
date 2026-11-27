from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import CORPUS, GOLDEN, FakeModel
from grounded_qa.api import create_app
from grounded_qa.cli import main
from grounded_qa.config import Settings
from grounded_qa.index import Index
from grounded_qa.llm import ModelResult, TransientModelError


def _client(tmp_path: Path, model: object | None = None) -> tuple[TestClient, Index]:
    settings = Settings(index_path=tmp_path / "idx.db", ingest_root=CORPUS.parent)
    index = Index(settings.index_path)
    app = create_app(settings, index=index, model=model)  # type: ignore[arg-type]
    return TestClient(app), index


def test_healthz_and_ingest(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    assert client.get("/healthz").json() == {"status": "ok", "documents": 0, "chunks": 0}

    res = client.post("/ingest", json={"path": "orbit-docs"})
    assert res.status_code == 200
    assert len(res.json()["added"]) == 10
    assert client.get("/healthz").json()["documents"] == 10

    assert client.post("/ingest", json={"path": "orbit-docs"}).json()["added"] == []


def test_ingest_rejects_paths_outside_root(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    assert client.post("/ingest", json={"path": "../../"}).status_code == 400
    assert client.post("/ingest", json={"path": str(tmp_path)}).status_code == 400
    assert client.post("/ingest", json={"path": "missing"}).status_code == 404


def test_ask(tmp_path: Path) -> None:
    model = FakeModel()
    client, index = _client(tmp_path, model)
    index.ingest_directory(CORPUS)

    res = client.post("/ask", json={"question": "What does the worker do on timeout?", "k": 3})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "answered"
    assert body["answer"] == "From the docs [1]."
    assert body["citations"][0]["path"] == body["retrieved"][0]["path"]
    assert len(body["retrieved"]) == 3
    assert len(model.calls[0][1]) == 3

    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "x", "k": 0}).status_code == 422


def test_ask_model_unavailable(tmp_path: Path) -> None:
    class Down(FakeModel):
        def generate(self, question: str, sources: object) -> ModelResult:  # type: ignore[override]
            raise TransientModelError("overloaded")

    client, index = _client(tmp_path, Down())
    index.ingest_directory(CORPUS)
    res = client.post("/ask", json={"question": "retry backoff"})
    assert res.status_code == 503


def test_cli_ingest_and_offline_eval(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "cli.db"
    assert main(["--index", str(db), "ingest", str(CORPUS)]) == 0
    out = capsys.readouterr().out
    assert "added 10" in out

    assert main(["--index", str(db), "ingest", str(CORPUS)]) == 0
    assert "unchanged 10" in capsys.readouterr().out

    report = tmp_path / "out" / "report.json"
    assert main(["--index", str(db), "eval", str(GOLDEN), "-k", "3", "--report", str(report)]) == 0
    out = capsys.readouterr().out
    assert "recall@3" in out
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["k"] == 3
    assert data["answers"] is None
    assert len(data["cases"]) == len(GOLDEN.read_text(encoding="utf-8").split("- id:")) - 1
