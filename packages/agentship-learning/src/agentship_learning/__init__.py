"""Continual learning: traces -> dataset -> candidate -> gate -> human approval -> promotion.

:class:`Evolution` holds the rules; a :class:`LearningStore` plugin holds the data.
"""

from __future__ import annotations

from .candidates import TUNABLE_FIELDS, apply_overlay, revision_id
from .dataset import Dataset, Example, Feedback, examples_from_traces, load_feedback
from .evaluate import EvalReport, ExampleResult, RunOutcome, contains_expected, evaluate
from .evolution import Evolution
from .gate import GateDecision, GatePolicy, compare
from .stores import FileStore, LearningStore, LedgerEvent, open_store
from .traces import RecordedTrace, read_otlp_json

__all__ = [
    "TUNABLE_FIELDS",
    "Dataset",
    "EvalReport",
    "Evolution",
    "Example",
    "ExampleResult",
    "Feedback",
    "FileStore",
    "GateDecision",
    "GatePolicy",
    "LearningStore",
    "LedgerEvent",
    "RecordedTrace",
    "RunOutcome",
    "apply_overlay",
    "compare",
    "contains_expected",
    "evaluate",
    "examples_from_traces",
    "load_feedback",
    "open_store",
    "read_otlp_json",
    "revision_id",
]
