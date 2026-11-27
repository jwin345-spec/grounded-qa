"""HTTP interface: POST /ask, POST /ingest, GET /healthz."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from grounded_qa.config import Settings
from grounded_qa.index import Index
from grounded_qa.llm import (
    AnswerModel,
    ClaudeAnswerModel,
    ModelRefusal,
    PermanentModelError,
    TransientModelError,
)
from grounded_qa.pipeline import QAService
from grounded_qa.retrieval import Bm25Retriever, Retriever


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=20)


class IngestRequest(BaseModel):
    path: str = Field(min_length=1)


def create_app(
    settings: Settings | None = None,
    *,
    index: Index | None = None,
    retriever: Retriever | None = None,
    model: AnswerModel | None = None,
) -> FastAPI:
    """Build the app. ``model`` defaults to Claude, created on the first /ask call so that
    /healthz and /ingest work without credentials."""
    cfg = settings or Settings.from_env()
    idx = index or Index(cfg.index_path)
    ret = retriever or Bm25Retriever(idx)
    state: dict[str, AnswerModel] = {} if model is None else {"model": model}

    def get_service() -> QAService:
        if "model" not in state:
            state["model"] = ClaudeAnswerModel(
                cfg.model, effort=cfg.effort, max_tokens=cfg.max_tokens
            )
        return QAService(ret, state["model"], top_k=cfg.top_k)

    app = FastAPI(title="grounded-qa", version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", **idx.stats()}

    @app.post("/ask")
    def ask(req: AskRequest) -> dict[str, Any]:
        try:
            return get_service().ask(req.question, k=req.k).to_dict()
        except TransientModelError as exc:
            raise HTTPException(503, f"model temporarily unavailable: {exc}") from exc
        except ModelRefusal as exc:
            raise HTTPException(422, str(exc)) from exc
        except PermanentModelError as exc:
            raise HTTPException(502, f"model request failed: {exc}") from exc

    @app.post("/ingest")
    def ingest(req: IngestRequest) -> dict[str, Any]:
        root = cfg.ingest_root.resolve()
        target = Path(req.path)
        target = (target if target.is_absolute() else root / target).resolve()
        if not target.is_relative_to(root):
            raise HTTPException(400, "path must be inside the configured ingest root")
        if not target.is_dir():
            raise HTTPException(404, "directory not found")
        return idx.ingest_directory(target).as_dict()

    return app
