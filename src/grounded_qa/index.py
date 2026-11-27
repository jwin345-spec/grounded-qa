"""SQLite-backed document index with an FTS5 table for BM25 keyword search.

Schema:

- ``documents``: one row per source file (relative path, content hash, chunk count).
- ``chunks``: one row per chunk (stable id, path, heading, char offsets, text).
- ``chunks_fts``: FTS5 index over heading + text, sharing ``rowid`` with ``chunks``.

Ingestion is incremental. A file is re-chunked only when its content hash (combined with
the chunker settings) changed; files that disappeared from the folder are removed.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from grounded_qa.chunking import ChunkerConfig, chunk_text

DOC_SUFFIXES = (".md", ".markdown", ".txt")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    path         TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    n_chunks     INTEGER NOT NULL,
    ingested_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    rowid      INTEGER PRIMARY KEY,
    chunk_id   TEXT NOT NULL UNIQUE,
    path       TEXT NOT NULL REFERENCES documents(path),
    ordinal    INTEGER NOT NULL,
    heading    TEXT NOT NULL,
    start_char INTEGER NOT NULL,
    end_char   INTEGER NOT NULL,
    text       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    heading, text, tokenize = 'porter unicode61'
);
"""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    path: str
    ordinal: int
    heading: str
    start: int
    end: int
    text: str


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    chunks_written: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "added": self.added,
            "updated": self.updated,
            "unchanged": self.unchanged,
            "removed": self.removed,
            "chunks_written": self.chunks_written,
        }


def make_chunk_id(path: str, ordinal: int, text: str) -> str:
    digest = hashlib.sha256(f"{path}\x00{ordinal}\x00{text}".encode()).hexdigest()
    return f"c{digest[:10]}"


def discover(root: Path) -> list[Path]:
    """Document files under ``root``, skipping hidden directories, in a stable order."""
    files = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in DOC_SUFFIXES
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    ]
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


class Index:
    def __init__(self, db_path: Path | str, chunker: ChunkerConfig | None = None) -> None:
        self.db_path = Path(db_path)
        self.chunker = chunker or ChunkerConfig()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # A short-lived connection per operation keeps the index safe to use from
        # FastAPI's thread pool without sharing a connection across threads.
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # -- ingestion -----------------------------------------------------------------

    def ingest_directory(self, root: Path | str) -> IngestReport:
        root = Path(root).resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"not a directory: {root}")
        report = IngestReport()
        seen: set[str] = set()
        fingerprint = self.chunker.fingerprint()
        with self._connect() as conn:
            known = {
                row["path"]: row["content_hash"]
                for row in conn.execute("SELECT path, content_hash FROM documents")
            }
            for file in discover(root):
                rel = file.relative_to(root).as_posix()
                seen.add(rel)
                text = file.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
                content_hash = hashlib.sha256(f"{fingerprint}\x00{text}".encode()).hexdigest()
                if known.get(rel) == content_hash:
                    report.unchanged.append(rel)
                    continue
                if rel in known:
                    self._delete_document(conn, rel)
                    report.updated.append(rel)
                else:
                    report.added.append(rel)
                report.chunks_written += self._insert_document(conn, rel, text, content_hash)
            for rel in sorted(set(known) - seen):
                self._delete_document(conn, rel)
                report.removed.append(rel)
        return report

    def _insert_document(
        self, conn: sqlite3.Connection, path: str, text: str, content_hash: str
    ) -> int:
        pieces = chunk_text(text, self.chunker)
        conn.execute(
            "INSERT INTO documents (path, content_hash, n_chunks, ingested_at) VALUES (?, ?, ?, ?)",
            (path, content_hash, len(pieces), datetime.now(UTC).isoformat()),
        )
        for piece in pieces:
            cur = conn.execute(
                "INSERT INTO chunks (chunk_id, path, ordinal, heading, start_char, end_char, text)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    make_chunk_id(path, piece.ordinal, piece.text),
                    path,
                    piece.ordinal,
                    piece.heading,
                    piece.start,
                    piece.end,
                    piece.text,
                ),
            )
            conn.execute(
                "INSERT INTO chunks_fts (rowid, heading, text) VALUES (?, ?, ?)",
                (cur.lastrowid, piece.heading, piece.text),
            )
        return len(pieces)

    @staticmethod
    def _delete_document(conn: sqlite3.Connection, path: str) -> None:
        conn.execute(
            "DELETE FROM chunks_fts WHERE rowid IN (SELECT rowid FROM chunks WHERE path = ?)",
            (path,),
        )
        conn.execute("DELETE FROM chunks WHERE path = ?", (path,))
        conn.execute("DELETE FROM documents WHERE path = ?", (path,))

    # -- reads -----------------------------------------------------------------------

    def stats(self) -> dict[str, int]:
        with self._connect() as conn:
            docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"documents": int(docs), "chunks": int(chunks)}

    def get_chunks(self, chunk_ids: list[str]) -> list[Chunk]:
        if not chunk_ids:
            return []
        marks = ",".join("?" for _ in chunk_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({marks})", chunk_ids
            ).fetchall()
        by_id = {row["chunk_id"]: _row_to_chunk(row) for row in rows}
        return [by_id[c] for c in chunk_ids if c in by_id]

    def search_fts(self, match_expr: str, limit: int) -> list[tuple[Chunk, float]]:
        """Run an FTS5 MATCH expression; returns chunks with BM25 scores (higher is better)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, bm25(chunks_fts, 2.0, 1.0) AS rank
                FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                ORDER BY rank, c.path, c.ordinal
                LIMIT ?
                """,
                (match_expr, limit),
            ).fetchall()
        # SQLite's bm25() is "lower is better" and negative; flip the sign for callers.
        return [(_row_to_chunk(row), -float(row["rank"])) for row in rows]


def _row_to_chunk(row: sqlite3.Row) -> Chunk:
    return Chunk(
        chunk_id=row["chunk_id"],
        path=row["path"],
        ordinal=row["ordinal"],
        heading=row["heading"],
        start=row["start_char"],
        end=row["end_char"],
        text=row["text"],
    )
