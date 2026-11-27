from __future__ import annotations

import shutil
from pathlib import Path

from grounded_qa.chunking import ChunkerConfig
from grounded_qa.index import Index
from grounded_qa.retrieval import (
    Bm25Retriever,
    RerankingRetriever,
    ScoredChunk,
    query_terms,
    to_match_expression,
)


def test_ingest_is_incremental(tmp_path: Path, corpus: Path) -> None:
    docs = tmp_path / "docs"
    shutil.copytree(corpus, docs)
    idx = Index(tmp_path / "index.db")

    first = idx.ingest_directory(docs)
    assert len(first.added) == 10
    assert first.chunks_written > 0
    total = idx.stats()["chunks"]

    second = idx.ingest_directory(docs)
    assert second.added == second.updated == second.removed == []
    assert len(second.unchanged) == 10
    assert second.chunks_written == 0
    assert idx.stats()["chunks"] == total

    (docs / "retries.md").write_text("# Retries\n\nNow configured per queue.\n", encoding="utf-8")
    (docs / "monitoring.md").unlink()
    (docs / "new.txt").write_text("A brand new page about quasar mode.\n", encoding="utf-8")
    third = idx.ingest_directory(docs)
    assert third.updated == ["retries.md"]
    assert third.removed == ["monitoring.md"]
    assert third.added == ["new.txt"]
    assert idx.stats()["documents"] == 10

    retriever = Bm25Retriever(idx)
    assert retriever.retrieve("quasar mode", 3)[0].chunk.path == "new.txt"
    # Old chunks of the updated and removed files are gone from the FTS index too.
    assert retriever.retrieve("SIGKILL", 5) == []
    assert all(h.chunk.path != "monitoring.md" for h in retriever.retrieve("histogram", 5))


def test_chunker_change_forces_rechunk(tmp_path: Path, corpus: Path) -> None:
    db = tmp_path / "index.db"
    Index(db).ingest_directory(corpus)
    report = Index(db, ChunkerConfig(max_chars=400, overlap_chars=80)).ingest_directory(corpus)
    assert len(report.updated) == 10


def test_hidden_directories_and_other_files_are_ignored(tmp_path: Path) -> None:
    (tmp_path / "docs" / ".git").mkdir(parents=True)
    (tmp_path / "docs" / ".git" / "notes.md").write_text("# secret\n\nhidden\n")
    (tmp_path / "docs" / "a.md").write_text("# A\n\nvisible\n")
    (tmp_path / "docs" / "image.png").write_bytes(b"\x89PNG")
    report = Index(tmp_path / "i.db").ingest_directory(tmp_path / "docs")
    assert report.added == ["a.md"]


def test_chunks_keep_offsets_into_source(index: Index, corpus: Path) -> None:
    hit = Bm25Retriever(index).retrieve("SIGKILL timeout", 1)[0]
    source = (corpus / hit.chunk.path).read_text(encoding="utf-8").replace("\r\n", "\n")
    assert source[hit.chunk.start : hit.chunk.end] == hit.chunk.text
    assert hit.chunk.heading == "Retries and timeouts > Timeouts"
    assert index.get_chunks([hit.chunk.chunk_id]) == [hit.chunk]


def test_bm25_ranks_relevant_document_first(index: Index) -> None:
    hits = Bm25Retriever(index).retrieve("How long is a worker join token valid?", 5)
    assert hits[0].chunk.path == "installation.md"
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(s > 0 for s in scores)


def test_query_sanitization_handles_fts_syntax(index: Index) -> None:
    nasty = 'what\'s "cron" OR* NEAR(x y) heading: -schedule ^ AND ('
    expr = to_match_expression(nasty)
    assert expr is not None
    assert all(part.startswith('"') and part.endswith('"') for part in expr.split(" OR "))
    # Would raise sqlite3.OperationalError if any FTS5 syntax leaked through.
    assert Bm25Retriever(index).retrieve(nasty, 3)


def test_stopword_only_or_unknown_query_returns_nothing(index: Index) -> None:
    assert query_terms("how do I?") == []
    assert Bm25Retriever(index).retrieve("how do I?", 5) == []
    assert Bm25Retriever(index).retrieve("zzzqqq", 5) == []


class ReverseReranker:
    def __init__(self) -> None:
        self.seen = 0

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        self.seen = len(candidates)
        return list(reversed(candidates))


def test_reranking_hook(index: Index) -> None:
    base = Bm25Retriever(index)
    reranker = ReverseReranker()
    hits = RerankingRetriever(base, reranker, candidate_multiplier=3).retrieve(
        "retry backoff delay", 2
    )
    candidates = base.retrieve("retry backoff delay", 6)
    assert reranker.seen == len(candidates) == 6
    assert [h.chunk.chunk_id for h in hits] == [c.chunk.chunk_id for c in candidates[::-1][:2]]
    assert [h.rank for h in hits] == [1, 2]
