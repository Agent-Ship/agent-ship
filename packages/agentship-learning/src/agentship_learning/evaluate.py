"""Replay a dataset against one spec through the real runtime and score every example.

Tool calls run live; recorded-tool replay is a follow-up.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from agentship.observability import RecordingObserver, semconv
from agentship.runtime import build_agent
from agentship.spec import AgentSpec

from .dataset import Dataset, Example

#: Score one answer: ``True``/``False``, or ``None`` when the example cannot be scored.
Scorer = Callable[[Example, str], bool | None]


@dataclass(frozen=True)
class RunOutcome:
    """What a runner returns for one example."""

    output: str
    cost_usd: float = 0.0


#: Run one input through an agent built from a spec.
Runner = Callable[[AgentSpec, str], Awaitable[RunOutcome]]


def contains_expected(example: Example, output: str) -> bool | None:
    """Pass when the expected answer appears in the output, ignoring case and outer whitespace."""
    if example.expected is None:
        return None
    return example.expected.strip().casefold() in output.casefold()


async def run_with_runtime(spec: AgentSpec, text: str) -> RunOutcome:
    """The default runner: one real turn through the AgentShip runtime."""
    observer = RecordingObserver()
    result = await build_agent(spec, observer=observer).run(text)
    cost = 0.0
    for root in observer.roots:
        for node in _walk(root):
            value = node.attrs.get(semconv.AS_COST_USD)
            if isinstance(value, int | float):
                cost += float(value)
    return RunOutcome(output="" if result.output is None else str(result.output), cost_usd=cost)


def _walk(node):
    yield node
    for child in node.children:
        yield from _walk(child)


@dataclass(frozen=True)
class ExampleResult:
    """One example's outcome under one spec."""

    example_id: str
    passed: bool | None
    output: str | None
    error: str | None
    cost_usd: float
    latency_ms: float


@dataclass(frozen=True)
class EvalReport:
    """Every example's outcome for one revision on one dataset version."""

    revision: str
    dataset_version: str
    results: tuple[ExampleResult, ...]

    @property
    def scored(self) -> tuple[ExampleResult, ...]:
        return tuple(r for r in self.results if r.passed is not None)

    @property
    def pass_rate(self) -> float:
        scored = self.scored
        return sum(1 for r in scored if r.passed) / len(scored) if scored else 0.0

    @property
    def total_cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.results)

    def by_id(self) -> dict[str, ExampleResult]:
        return {r.example_id: r for r in self.results}


async def evaluate(
    spec: AgentSpec,
    dataset: Dataset,
    *,
    revision: str,
    runner: Runner | None = None,
    scorers: Sequence[Scorer] = (contains_expected,),
) -> EvalReport:
    """Run and score every example; a crash fails it, and every applicable scorer must pass."""
    runner = runner or run_with_runtime
    results: list[ExampleResult] = []
    for example in dataset.examples:
        start = time.perf_counter()
        try:
            outcome = await runner(spec, example.input)
        except Exception as exc:  # noqa: BLE001 - a crashing candidate is a failing candidate
            results.append(
                ExampleResult(
                    example_id=example.id,
                    passed=False if example.expected is not None else None,
                    output=None,
                    error=f"{type(exc).__name__}: {exc}",
                    cost_usd=0.0,
                    latency_ms=(time.perf_counter() - start) * 1000,
                )
            )
            continue
        verdicts = [v for v in (s(example, outcome.output) for s in scorers) if v is not None]
        results.append(
            ExampleResult(
                example_id=example.id,
                passed=all(verdicts) if verdicts else None,
                output=outcome.output,
                error=None,
                cost_usd=outcome.cost_usd,
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        )
    return EvalReport(revision=revision, dataset_version=dataset.version, results=tuple(results))
