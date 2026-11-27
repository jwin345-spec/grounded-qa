"""Command line interface: ``gqa ingest``, ``gqa ask``, ``gqa eval``, ``gqa serve``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from grounded_qa.config import Settings
from grounded_qa.eval import format_summary, load_golden_set, run_eval
from grounded_qa.index import Index
from grounded_qa.llm import ClaudeAnswerModel, ModelError
from grounded_qa.pipeline import QAService, format_answer
from grounded_qa.retrieval import Bm25Retriever


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gqa", description=__doc__)
    p.add_argument("--index", type=Path, help="index database (default: $GQA_INDEX_PATH)")
    sub = p.add_subparsers(dest="command", required=True)

    ing = sub.add_parser("ingest", help="index a folder of .md/.txt files (incremental)")
    ing.add_argument("directory", type=Path)

    ask = sub.add_parser("ask", help="answer a question from the indexed documents")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, help="number of chunks to retrieve")
    ask.add_argument("--json", action="store_true", help="print the full result as JSON")

    ev = sub.add_parser("eval", help="evaluate against a golden set (YAML or JSONL)")
    ev.add_argument("golden", type=Path)
    ev.add_argument("-k", type=int, default=5, help="cutoff for retrieval metrics")
    ev.add_argument("--docs", type=Path, help="ingest this folder before evaluating")
    ev.add_argument("--grade", action="store_true", help="also grade answers (calls the model)")
    ev.add_argument("--report", type=Path, default=Path("eval-report.json"))

    srv = sub.add_parser("serve", help="run the HTTP API")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    return p


def _model(settings: Settings) -> ClaudeAnswerModel:
    return ClaudeAnswerModel(settings.model, effort=settings.effort, max_tokens=settings.max_tokens)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = Settings.from_env()
    index_path = args.index or settings.index_path

    if args.command == "serve":
        import uvicorn

        from grounded_qa.api import create_app

        uvicorn.run(create_app(settings, index=Index(index_path)), host=args.host, port=args.port)
        return 0

    index = Index(index_path)
    retriever = Bm25Retriever(index)

    if args.command == "ingest":
        report = index.ingest_directory(args.directory)
        print(
            f"added {len(report.added)}, updated {len(report.updated)}, "
            f"unchanged {len(report.unchanged)}, removed {len(report.removed)}; "
            f"{report.chunks_written} chunks written"
        )
        stats = index.stats()
        print(f"index: {stats['documents']} documents, {stats['chunks']} chunks ({index_path})")
        return 0

    if args.command == "ask":
        try:
            service = QAService(retriever, _model(settings), top_k=settings.top_k)
            answer = service.ask(args.question, k=args.k)
        except ModelError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(answer.to_dict(), indent=2) if args.json else format_answer(answer))
        return 0

    # eval
    if args.docs:
        index.ingest_directory(args.docs)
    cases = load_golden_set(args.golden)
    grader = None
    if args.grade:
        try:
            grader = QAService(retriever, _model(settings))
        except ModelError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    result = run_eval(cases, retriever, k=args.k, service=grader)
    print(format_summary(result))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    print(f"\nreport written to {args.report}")
    return 0
