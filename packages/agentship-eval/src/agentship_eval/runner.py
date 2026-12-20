"""Offline evaluation runner and structured reporting."""

from __future__ import annotations

import inspect
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from agentship.observability import RecordingObserver, semconv
from agentship.observability.trace_view import TraceView
from agentship.runtime import build_agent
from agentship.spec import AgentSpec

from .dataset import EvalCase, EvalDataset
from .scorers import ContainsScorer, Scorer, ScoreResult


@dataclass(frozen=True)
class RunOutcome:
    """Output, cost, latency, and optional trace from running one eval case."""

    output: str
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    trace: TraceView | None = None


Runner = Callable[[AgentSpec, str], Awaitable[RunOutcome]]


def _sum_trace_cost(trace: TraceView) -> float:
    total = 0.0
    for span in trace.model_spans():
        cost = span.attributes.get(semconv.AS_COST_USD)
        if isinstance(cost, int | float):
            total += float(cost)
    return total


async def run_with_runtime(spec: AgentSpec, text: str) -> RunOutcome:
    """Run ``spec`` once through ``build_agent`` with an in-memory ``RecordingObserver``."""
    observer = RecordingObserver()
    agent = build_agent(spec, observer=observer)
    start = time.perf_counter()
    result = await agent.run(text)
    latency_ms = (time.perf_counter() - start) * 1000.0
    try:
        trace: TraceView | None = observer.trace_view()
    except (RuntimeError, ValueError):
        trace = None
    cost_usd = _sum_trace_cost(trace) if trace is not None else 0.0
    return RunOutcome(output=result.output, cost_usd=cost_usd, latency_ms=latency_ms, trace=trace)


@dataclass(frozen=True)
class CaseResult:
    """Evaluation result for a single :class:`EvalCase`."""

    case_id: str
    input: str
    output: str
    scores: tuple[ScoreResult, ...]
    passed: bool | None
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    error: str | None = None
    trace: TraceView | None = field(default=None, repr=False)


@dataclass(frozen=True)
class EvalReport:
    """Aggregated evaluation report for one spec on one dataset."""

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
        return self.passed_count / self.scored_count if self.scored_count else 0.0

    @property
    def total_cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.results)

    @property
    def mean_latency_ms(self) -> float:
        return sum(r.latency_ms for r in self.results) / len(self.results) if self.results else 0.0

    def by_id(self) -> dict[str, CaseResult]:
        return {r.case_id: r for r in self.results}

    def passed_threshold(self, min_pass_rate: float) -> bool:
        """Return whether the report meets ``min_pass_rate`` (requires >= 1 scored case)."""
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
        """Render a human-readable pass/cost/latency summary table."""
        header = (
            f"Eval: {self.spec_name}  Dataset: {self.dataset_name} ({self.dataset_version})  "
            f"Pass: {self.passed_count}/{self.scored_count} ({self.pass_rate * 100:.1f}%)  "
            f"Cost: ${self.total_cost_usd:.4f}  Mean latency: {self.mean_latency_ms:.1f}ms"
        )
        lines = [
            header,
            f"{'CASE':<16} {'STATUS':<8} {'LATENCY':<10} {'COST':<10} DETAIL",
            "-" * 72,
        ]
        for r in self.results:
            status = "PASS" if r.passed is True else ("FAIL" if r.passed is False else "SKIP")
            detail = r.error or "; ".join(
                f"{s.scorer}={s.reason}" for s in r.scores if s.reason and s.passed is not True
            )
            lines.append(
                f"{r.case_id:<16} {status:<8} {r.latency_ms:<8.1f}ms ${r.cost_usd:<9.4f} {detail}"
            )
        return "\n".join(lines)


async def _score_one(scorer: Scorer, case: EvalCase, outcome: RunOutcome) -> ScoreResult:
    try:
        res = scorer.score(case, outcome.output, trace=outcome.trace)
        return await res if inspect.isawaitable(res) else res
    except Exception as exc:  # noqa: BLE001 - isolate failing scorer per case
        return ScoreResult(scorer.name, False, 0.0, reason=f"scorer error: {exc}")


async def run_eval(
    spec: AgentSpec,
    dataset: EvalDataset,
    *,
    scorers: Sequence[Scorer] | None = None,
    runner: Runner | None = None,
) -> EvalReport:
    """Evaluate ``spec`` on every case in ``dataset`` and return an :class:`EvalReport`."""
    active_scorers: tuple[Scorer, ...] = tuple(scorers) if scorers else (ContainsScorer(),)
    exec_fn = runner or run_with_runtime
    results: list[CaseResult] = []

    for case in dataset.cases:
        try:
            outcome = await exec_fn(spec, case.input)
        except Exception as exc:  # noqa: BLE001 - isolate failing case from report
            results.append(
                CaseResult(
                    case_id=case.id,
                    input=case.input,
                    output="",
                    scores=(),
                    passed=False,
                    error=str(exc),
                )
            )
            continue

        scores = tuple([await _score_one(s, case, outcome) for s in active_scorers])
        verdicts = [s.passed for s in scores if s.passed is not None]
        passed: bool | None = all(verdicts) if verdicts else None
        results.append(
            CaseResult(
                case_id=case.id,
                input=case.input,
                output=outcome.output,
                scores=scores,
                passed=passed,
                cost_usd=outcome.cost_usd,
                latency_ms=outcome.latency_ms,
                trace=outcome.trace,
            )
        )

    return EvalReport(
        spec_name=spec.name,
        dataset_name=dataset.name,
        dataset_version=dataset.version,
        scorer_names=tuple(s.name for s in active_scorers),
        results=tuple(results),
    )
