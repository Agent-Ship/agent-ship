"""Pluggable :class:`Scorer` protocol and default ``contains`` scorer."""

from __future__ import annotations

from collections.abc import Awaitable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ..errors import AgentShipError
from .dataset import EvalCase

if TYPE_CHECKING:
    from ..observability import TraceView


@dataclass(frozen=True)
class ScoreResult:
    """Outcome of one scorer on one case. ``passed=None`` means unscorable (abstained)."""

    scorer: str
    passed: bool | None
    score: float | None = None
    reason: str | None = None


@runtime_checkable
class Scorer(Protocol):
    """Pluggable scorer seam — sync or async, compatible with continual-learning gates."""

    name: str

    def score(
        self, case: EvalCase, output: str, *, trace: TraceView | None = None
    ) -> ScoreResult | Awaitable[ScoreResult]: ...


class ContainsScorer:
    """Pass when ``case.expected`` appears in output (case-insensitive substring match)."""

    name = "contains"

    def score(self, case: EvalCase, output: str, *, trace: TraceView | None = None) -> ScoreResult:
        if case.expected is None:
            return ScoreResult(self.name, None, reason="no expected value")
        ok = case.expected.strip().casefold() in output.casefold()
        return ScoreResult(self.name, ok, 1.0 if ok else 0.0)


BUILTIN_SCORERS: dict[str, type[Any]] = {
    "contains": ContainsScorer,
}


def resolve_scorer(name: str, **_kwargs: Any) -> Scorer:
    """Resolve a built-in scorer by name."""
    cls = BUILTIN_SCORERS.get(name)
    if cls is None:
        known = ", ".join(sorted(BUILTIN_SCORERS))
        raise AgentShipError(f"unknown scorer {name!r} (available: {known})")
    return cls()
