"""Vendor-free evaluation kernel: datasets, scorer protocol, and offline runner."""

from __future__ import annotations

from .dataset import EvalCase, EvalDataset, load_dataset
from .runner import CaseResult, EvalReport, Runner, RunOutcome, run_eval, run_with_runtime
from .scorers import BUILTIN_SCORERS, ContainsScorer, Scorer, ScoreResult, resolve_scorer

__all__ = [
    "BUILTIN_SCORERS",
    "CaseResult",
    "ContainsScorer",
    "EvalCase",
    "EvalDataset",
    "EvalReport",
    "RunOutcome",
    "Runner",
    "ScoreResult",
    "Scorer",
    "load_dataset",
    "resolve_scorer",
    "run_eval",
    "run_with_runtime",
]
