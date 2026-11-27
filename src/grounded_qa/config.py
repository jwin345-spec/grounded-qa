"""Settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    index_path: Path = Path(".gqa/index.db")
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    top_k: int = 6
    max_tokens: int = 16000
    ingest_root: Path = Path(".")

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ
        return cls(
            index_path=Path(env.get("GQA_INDEX_PATH", ".gqa/index.db")),
            model=env.get("GQA_MODEL", "claude-opus-5-5"),
            effort=env.get("GQA_EFFORT", "medium"),
            top_k=int(env.get("GQA_TOP_K", "6")),
            max_tokens=int(env.get("GQA_MAX_TOKENS", "16000")),
            ingest_root=Path(env.get("GQA_INGEST_ROOT", ".")),
        )
