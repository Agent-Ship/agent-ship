"""Built-in scorers and the pluggable :class:`Scorer` protocol."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ..errors import AgentShipError
from .dataset import EvalCase

if TYPE_CHECKING:
    from ..observability import TraceView
    from ..spec import AgentSpec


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


class ExactMatchScorer:
    """Pass when trimmed output equals ``case.expected`` (case-insensitive by default)."""

    name = "exact"

    def __init__(self, *, case_sensitive: bool = False) -> None:
        self.case_sensitive = case_sensitive

    def score(self, case: EvalCase, output: str, *, trace: TraceView | None = None) -> ScoreResult:
        if case.expected is None:
            return ScoreResult(self.name, None, reason="no expected value")
        actual, expected = output.strip(), case.expected.strip()
        ok = actual == expected if self.case_sensitive else actual.casefold() == expected.casefold()
        return ScoreResult(self.name, ok, 1.0 if ok else 0.0)


class ContainsScorer:
    """Pass when ``case.expected`` appears in output (case-insensitive substring match)."""

    name = "contains"

    def score(self, case: EvalCase, output: str, *, trace: TraceView | None = None) -> ScoreResult:
        if case.expected is None:
            return ScoreResult(self.name, None, reason="no expected value")
        ok = case.expected.strip().casefold() in output.casefold()
        return ScoreResult(self.name, ok, 1.0 if ok else 0.0)


class RegexScorer:
    """Pass when ``case.pattern`` (or ``case.expected``) matches output via ``re.search``."""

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


_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _extract_json(text: str) -> Any:
    raw = text.strip()
    if match := _FENCE_RE.search(raw):
        raw = match.group(1).strip()
    return json.loads(raw)


class JsonFieldsScorer:
    """Parse output JSON and check every key/value in ``expected_json`` (or JSON ``expected``)."""

    name = "json_fields"

    def score(self, case: EvalCase, output: str, *, trace: TraceView | None = None) -> ScoreResult:
        expected = case.expected_json
        if expected is None and case.expected is not None:
            try:
                parsed_exp = json.loads(case.expected)
            except json.JSONDecodeError:
                return ScoreResult(self.name, None, reason="expected is not JSON")
            if isinstance(parsed_exp, dict):
                expected = parsed_exp
        if expected is None:
            return ScoreResult(self.name, None, reason="no expected_json")
        try:
            actual = _extract_json(output)
        except json.JSONDecodeError as exc:
            return ScoreResult(self.name, False, 0.0, reason=f"output is not valid JSON: {exc}")
        if not isinstance(actual, dict):
            return ScoreResult(self.name, False, 0.0, reason="output JSON is not an object")
        mismatches = [
            f"{k}: got {actual.get(k)!r}, expected {v!r}"
            for k, v in expected.items()
            if actual.get(k) != v
        ]
        ok = not mismatches
        score = (len(expected) - len(mismatches)) / len(expected) if expected else 1.0
        return ScoreResult(self.name, ok, score, reason="; ".join(mismatches) or None)


JudgeFn = Callable[[str], str | Awaitable[str]]


class LLMJudgeScorer:
    """Score via an LLM judge callable or an :class:`AgentSpec` (runs through the runtime)."""

    name = "llm_judge"

    def __init__(
        self,
        *,
        judge_fn: JudgeFn | None = None,
        judge_spec: AgentSpec | None = None,
        rubric: str | None = None,
    ) -> None:
        if judge_fn is None and judge_spec is None:
            raise AgentShipError("llm_judge requires either judge_fn or judge_spec")
        self._judge_fn = judge_fn
        self._judge_spec = judge_spec
        self.rubric = rubric or "Answer is accurate, complete, and satisfies the expected output."

    def _build_prompt(self, case: EvalCase, output: str) -> str:
        expected = case.expected if case.expected is not None else "(none)"
        return (
            f"Rubric: {self.rubric}\n"
            f"Input: {case.input}\n"
            f"Expected: {expected}\n"
            f"Actual: {output}\n"
            'Respond with JSON: {"passed": true|false, "score": 0.0-1.0, "reason": "..."}'
        )

    async def score(
        self, case: EvalCase, output: str, *, trace: TraceView | None = None
    ) -> ScoreResult:
        prompt = self._build_prompt(case, output)
        if self._judge_fn is not None:
            raw = self._judge_fn(prompt)
            text = str(await raw if inspect.isawaitable(raw) else raw)
        else:
            from ..runtime import build_agent

            assert self._judge_spec is not None
            res = await build_agent(self._judge_spec).run(prompt)
            text = "" if res.output is None else str(res.output)
        return self._parse_verdict(text)

    def _parse_verdict(self, text: str) -> ScoreResult:
        try:
            data = _extract_json(text)
            if isinstance(data, dict) and "passed" in data:
                passed = bool(data["passed"])
                raw_score = data.get("score")
                score = float(raw_score) if isinstance(raw_score, int | float) else float(passed)
                reason = str(data["reason"]) if data.get("reason") is not None else None
                return ScoreResult(self.name, passed, score, reason=reason)
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
        upper = text.strip().upper()
        if upper.startswith("PASS"):
            return ScoreResult(self.name, True, 1.0, reason=text.strip())
        if upper.startswith("FAIL"):
            return ScoreResult(self.name, False, 0.0, reason=text.strip())
        return ScoreResult(self.name, False, 0.0, reason=f"unparseable judge output: {text[:120]}")


BUILTIN_SCORERS: dict[str, type[Any]] = {
    "exact": ExactMatchScorer,
    "contains": ContainsScorer,
    "regex": RegexScorer,
    "json_fields": JsonFieldsScorer,
    "llm_judge": LLMJudgeScorer,
}


def resolve_scorer(
    name: str,
    *,
    judge_spec: AgentSpec | None = None,
    judge_fn: JudgeFn | None = None,
    rubric: str | None = None,
) -> Scorer:
    """Resolve a built-in scorer by name, wiring judge options for ``llm_judge``."""
    if name == "llm_judge":
        return LLMJudgeScorer(judge_fn=judge_fn, judge_spec=judge_spec, rubric=rubric)
    cls = BUILTIN_SCORERS.get(name)
    if cls is None:
        known = ", ".join(sorted(BUILTIN_SCORERS))
        raise AgentShipError(f"unknown scorer {name!r} (available: {known})")
    return cls()
