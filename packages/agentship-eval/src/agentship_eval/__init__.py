"""Offline evaluation and baseline-vs-variant experiments for AgentShip specs."""

from __future__ import annotations

from .dataset import EvalCase, EvalDataset, load_dataset
from .experiment import (
    ExperimentReport,
    MemberOverride,
    VariantDelta,
    VariantOverride,
    apply_variant,
    load_variants,
    run_experiment,
)
from .runner import CaseResult, EvalReport, Runner, RunOutcome, run_eval, run_with_runtime
from .scorers import (
    SCORERS,
    ContainsScorer,
    ExactMatchScorer,
    JsonFieldsScorer,
    LLMJudgeScorer,
    RegexScorer,
    Scorer,
    ScoreResult,
    resolve_scorer,
)

__all__ = [
    "SCORERS",
    "CaseResult",
    "ContainsScorer",
    "EvalCase",
    "EvalDataset",
    "EvalReport",
    "ExactMatchScorer",
    "ExperimentReport",
    "JsonFieldsScorer",
    "LLMJudgeScorer",
    "MemberOverride",
    "RegexScorer",
    "RunOutcome",
    "Runner",
    "ScoreResult",
    "Scorer",
    "VariantDelta",
    "VariantOverride",
    "apply_variant",
    "load_dataset",
    "load_variants",
    "resolve_scorer",
    "run_eval",
    "run_experiment",
    "run_with_runtime",
]
