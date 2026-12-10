"""Scorer protocol, ``agentship.scorers`` plugin registry, and built-in scorers."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from agentship.errors import AgentShipError
from agentship.observability.trace_view import TraceView
from agentship.registry import Registry
from agentship.runtime import build_agent
from agentship.spec import AgentSpec

from .dataset import EvalCase

#: Plugin registry populated from the ``agentship.scorers`` entry-point group.
SCORERS: Registry[Any] = Registry("agentship.scorers", label="scorer")

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass(frozen=True)
class ScoreResult:
    """One scorer's verdict; ``passed=None`` means unscorable/abstained."""

    scorer: str
    passed: bool | None
    score: float | None = None
    reason: str | None = None


@runtime_checkable
class Scorer(Protocol):
    """Protocol for sync or async evaluation scorers."""

    name: str

    def score(
        self,
        case: EvalCase,
        output: str,
        *,
        trace: TraceView | None = None,
    ) -> ScoreResult | Awaitable[ScoreResult]: ...


class ContainsScorer:
    """Case-insensitive substring check against ``case.expected``."""

    name = "contains"

    def score(self, case: EvalCase, output: str, *, trace: TraceView | None = None) -> ScoreResult:
        if case.expected is None:
            return ScoreResult(self.name, None, reason="no expected value")
        ok = case.expected.strip().casefold() in output.casefold()
        return ScoreResult(self.name, ok, 1.0 if ok else 0.0)


class ExactMatchScorer:
    """Whitespace-stripped exact comparison against ``case.expected``."""

    name = "exact"

    def __init__(self, *, case_sensitive: bool = False) -> None:
        self._case_sensitive = case_sensitive

    def score(self, case: EvalCase, output: str, *, trace: TraceView | None = None) -> ScoreResult:
        if case.expected is None:
            return ScoreResult(self.name, None, reason="no expected value")
        lhs, rhs = output.strip(), case.expected.strip()
        ok = (lhs == rhs) if self._case_sensitive else (lhs.casefold() == rhs.casefold())
        return ScoreResult(self.name, ok, 1.0 if ok else 0.0)


class RegexScorer:
    """Regex search against ``case.pattern`` (falling back to ``case.expected``)."""

    name = "regex"

    def score(self, case: EvalCase, output: str, *, trace: TraceView | None = None) -> ScoreResult:
        pattern = case.pattern if case.pattern is not None else case.expected
        if pattern is None:
            return ScoreResult(self.name, None, reason="no pattern or expected value")
        try:
            ok = re.search(pattern, output) is not None
        except re.error as exc:
            return ScoreResult(self.name, False, 0.0, reason=f"invalid regex: {exc}")
        return ScoreResult(self.name, ok, 1.0 if ok else 0.0)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    for candidate in (stripped, *_JSON_FENCE_RE.findall(stripped)):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


class JsonFieldsScorer:
    """Parse a JSON object (raw or fenced) and check all ``case.expected_json`` fields."""

    name = "json_fields"

    def score(self, case: EvalCase, output: str, *, trace: TraceView | None = None) -> ScoreResult:
        if case.expected_json is None:
            return ScoreResult(self.name, None, reason="no expected_json")
        parsed = _extract_json_object(output)
        if parsed is None:
            return ScoreResult(self.name, False, 0.0, reason="output is not a JSON object")
        if not case.expected_json:
            return ScoreResult(self.name, True, 1.0)
        mismatches = [k for k, v in case.expected_json.items() if parsed.get(k) != v]
        matched = len(case.expected_json) - len(mismatches)
        ratio = matched / len(case.expected_json)
        reason = f"mismatched keys: {', '.join(mismatches)}" if mismatches else None
        return ScoreResult(self.name, not mismatches, ratio, reason=reason)


def _parse_judge_verdict(raw: str, scorer_name: str) -> ScoreResult:
    parsed = _extract_json_object(raw)
    if parsed is not None and isinstance(parsed.get("passed"), bool):
        passed = parsed["passed"]
        score_val = parsed.get("score")
        score = float(score_val) if isinstance(score_val, int | float) else (1.0 if passed else 0.0)
        reason = str(parsed["reason"]) if parsed.get("reason") is not None else None
        return ScoreResult(scorer_name, passed, score, reason=reason)
    head = raw.strip().upper()
    if head.startswith("PASS"):
        return ScoreResult(scorer_name, True, 1.0, reason=raw.strip())
    if head.startswith("FAIL"):
        return ScoreResult(scorer_name, False, 0.0, reason=raw.strip())
    return ScoreResult(scorer_name, False, 0.0, reason=f"unparseable judge output: {raw[:80]}")


class LLMJudgeScorer:
    """Rubric scorer backed by a ``judge_fn`` callable or a judge ``AgentSpec``."""

    name = "llm_judge"

    def __init__(
        self,
        *,
        judge_fn: Callable[[str], str | Awaitable[str]] | None = None,
        judge_spec: AgentSpec | None = None,
        rubric: str = "Verify the output accurately answers the input and matches expectations.",
    ) -> None:
        if judge_fn is None and judge_spec is None:
            raise AgentShipError("llm_judge requires either judge_fn or judge_spec")
        self._judge_fn = judge_fn
        self._judge_spec = judge_spec
        self._rubric = rubric

    def _build_prompt(self, case: EvalCase, output: str) -> str:
        expected = case.expected if case.expected is not None else "(none)"
        return (
            f"Rubric: {self._rubric}\n"
            f"Input: {case.input}\n"
            f"Expected: {expected}\n"
            f"Output: {output}\n"
            'Respond with JSON: {"passed": true|false, "score": 0.0-1.0, "reason": "..."}'
        )

    async def score(
        self, case: EvalCase, output: str, *, trace: TraceView | None = None
    ) -> ScoreResult:
        prompt = self._build_prompt(case, output)
        if self._judge_fn is not None:
            res = self._judge_fn(prompt)
            raw = await res if inspect.isawaitable(res) else res
        else:
            assert self._judge_spec is not None
            agent = build_agent(self._judge_spec)
            raw = (await agent.run(prompt)).output
        return _parse_judge_verdict(str(raw), self.name)


def resolve_scorer(name: str, **kwargs: Any) -> Scorer:
    """Resolve a scorer by registered name from the ``agentship.scorers`` plugin registry."""
    provider = SCORERS.get(name)
    if provider is None:
        known = ", ".join(SCORERS.names())
        raise AgentShipError(f"unknown scorer {name!r} (available: {known})")
    if isinstance(provider, Scorer) and not isinstance(provider, type):
        return provider
    return provider(**kwargs) if kwargs else provider()
