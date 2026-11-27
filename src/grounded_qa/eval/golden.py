"""Golden-set loading (YAML or JSONL).

Each case has a question and either the source files that should answer it or
``expect_insufficient: true`` for questions the documents cannot answer::

    cases:
      - id: retry-default
        question: How many times does Orbit retry a failed job by default?
        expected_sources: [retries.md]
        must_include: ["3"]
      - id: no-kubernetes
        question: Does Orbit have a Kubernetes operator?
        expect_insufficient: true
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class GoldenCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question: str = Field(min_length=1)
    expected_sources: list[str] = Field(default_factory=list)
    must_include: list[str] = Field(default_factory=list)
    expect_insufficient: bool = False

    @model_validator(mode="after")
    def _check(self) -> GoldenCase:
        if self.expect_insufficient and (self.expected_sources or self.must_include):
            raise ValueError(
                f"case {self.id!r}: expect_insufficient cases take no expected_sources "
                "or must_include"
            )
        if not self.expect_insufficient and not self.expected_sources:
            raise ValueError(f"case {self.id!r}: needs expected_sources or expect_insufficient")
        return self


def load_golden_set(path: Path | str) -> list[GoldenCase]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    raw: Any
    if path.suffix.lower() == ".jsonl":
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        raw = yaml.safe_load(text)
        if isinstance(raw, dict):
            raw = raw.get("cases", [])
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a list of cases or a mapping with 'cases'")
    cases = [GoldenCase.model_validate(item) for item in raw]
    ids = [c.id for c in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate case ids: {', '.join(duplicates)}")
    return cases
