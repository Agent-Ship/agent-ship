"""Offline-capable evaluation runner and structured report."""

from __future__ import annotations

import inspect
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..observability import RecordingObserver, TraceView, semconv
from ..spec import AgentSpec
from .dataset import EvalDataset
from .scorers import ContainsScorer, Scorer, ScoreResult


@dataclass(frozen=True)
class RunOutcome:
    """What a runner returns for one evaluated case."""

    output: str
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    trace: TraceView | None = None


Runner = Callable[[AgentSpec, str], Awaitable[RunOutcome]]


async def run_with_runtime(spec: AgentSpec, text: str) -> RunOutcome:
    """Default runner: execute one turn through ``build_agent`` with ``RecordingObserver``."""
    from ..runtime import build_agent

    observer = RecordingObserver()
    start = time.perf_counter()
    result = await build_agent(spec, observer=observer).run(text)
    latency_ms = (time.perf_counter() - start) * 1000.0
    trace = observer.trace_view() if observer.roots else None
    cost = 0.0
    if trace is not None:
        for span in trace.spans():
            val = span.attrs.get(semconv.AS_COST_USD)
            if isinstance(val, int | float):
                cost += float(val)
    return RunOutcome(
        output="" if result.output is None else str(result.output),
        cost_usd=cost,
        latency_ms=latency_ms,
        trace=trace,
    )


@dataclass(frozen=True)
class CaseResult:
    """Outcome of running and scoring one dataset case."""

    case_id: str
    input: str
    output: str | None
    scores: tuple[ScoreResult, ...]
    passed: bool | None
    error: str | None
    cost_usd: float
    latency_ms: float


@dataclass(frozen=True)
class EvalReport:
    """Aggregated evaluation report for one spec on one dataset version."""

    spec_name: str
    dataset_name: str
    dataset_version: str
    scorer_names: tuple[str, ...]
    results: tuple[CaseResult, ...]

    @property
    def scored_count(self) -> int:
        return sum(1 for r in self.results if r.passed is not None)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed is True)

    @property
    def pass_rate(self) -> float:
        scored = self.scored_count
        return self.passed_count / scored if scored else 0.0

    @property
    def total_cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.results)

    @property
    def mean_latency_ms(self) -> float:
        return sum(r.latency_ms for r in self.results) / len(self.results) if self.results else 0.0

    def by_id(self) -> dict[str, CaseResult]:
        return {r.case_id: r for r in self.results}

    def passed_threshold(self, min_pass_rate: float) -> bool:
        """Whether the report meets ``min_pass_rate`` (requires at least one scored case)."""
        return self.scored_count > 0 and self.pass_rate >= min_pass_rate

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_name": self.spec_name,
            "dataset_name": self.dataset_name,
            "dataset_version": self.dataset_version,
            "scorers": list(self.scorer_names),
            "passed_count": self.passed_count,
            "scored_count": self.scored_count,
            "total_cases": len(self.results),
            "pass_rate": round(self.pass_rate, 4),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "results": [
                {
                    "case_id": r.case_id,
                    "passed": r.passed,
                    "output": r.output,
                    "error": r.error,
                    "cost_usd": r.cost_usd,
                    "latency_ms": round(r.latency_ms, 2),
                    "scores": [
                        {
                            "scorer": s.scorer,
                            "passed": s.passed,
                            "score": s.score,
                            "reason": s.reason,
                        }
                        for s in r.scores
                    ],
                }
                for r in self.results
            ],
        }

    def format_table(self) -> str:
        lines = [
            f"Eval: {self.spec_name} on {self.dataset_name} ({self.dataset_version})",
            f"Pass rate: {self.passed_count}/{self.scored_count} ({self.pass_rate:.1%}) | "
            f"Cost: ${self.total_cost_usd:.4f} | Mean latency: {self.mean_latency_ms:.1f}ms",
            "-" * 72,
        ]
        for r in self.results:
            status = "PASS" if r.passed is True else ("SKIP" if r.passed is None else "FAIL")
            detail = r.error or "; ".join(s.reason for s in r.scores if s.reason) or ""
            suffix = f" — {detail}" if detail else ""
            lines.append(f"  [{status}] {r.case_id} ({r.latency_ms:.1f}ms){suffix}")
        return "\n".join(lines)


async def run_eval(
    spec: AgentSpec,
    dataset: EvalDataset,
    *,
    scorers: Sequence[Scorer] | None = None,
    runner: Runner | None = None,
) -> EvalReport:
    """Run every case in ``dataset`` against ``spec`` and score each output."""
    active_scorers: tuple[Scorer, ...] = tuple(scorers) if scorers else (ContainsScorer(),)
    active_runner = runner or run_with_runtime
    results: list[CaseResult] = []

    for case in dataset.cases:
        start = time.perf_counter()
        try:
            outcome = await active_runner(spec, case.input)
        except Exception as exc:  # noqa: BLE001 - a crashing turn is a failing case
            elapsed = (time.perf_counter() - start) * 1000.0
            results.append(CaseResult(case.id, case.input, None, (), False, str(exc), 0.0, elapsed))
            continue

        elapsed = outcome.latency_ms or (time.perf_counter() - start) * 1000.0
        case_scores: list[ScoreResult] = []
        for scorer in active_scorers:
            try:
                raw = scorer.score(case, outcome.output, trace=outcome.trace)
                res = await raw if inspect.isawaitable(raw) else raw
            except Exception as exc:  # noqa: BLE001 - a crashing scorer fails the case
                res = ScoreResult(scorer.name, False, 0.0, reason=f"scorer error: {exc}")
            case_scores.append(res)

        verdicts = [s.passed for s in case_scores if s.passed is not None]
        passed: bool | None = all(verdicts) if verdicts else None
        results.append(
            CaseResult(
                case.id,
                case.input,
                outcome.output,
                tuple(case_scores),
                passed,
                None,
                outcome.cost_usd,
                elapsed,
            )
        )

    return EvalReport(
        spec_name=spec.name,
        dataset_name=dataset.name,
        dataset_version=dataset.version,
        scorer_names=tuple(s.name for s in active_scorers),
        results=tuple(results),
    )
