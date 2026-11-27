"""Evaluation harness: golden sets, retrieval metrics and optional answer grading."""

from grounded_qa.eval.golden import GoldenCase, load_golden_set
from grounded_qa.eval.runner import EvalReport, format_summary, run_eval

__all__ = ["EvalReport", "GoldenCase", "format_summary", "load_golden_set", "run_eval"]
