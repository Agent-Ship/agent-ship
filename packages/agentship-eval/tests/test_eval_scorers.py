"""Tests for built-in scorers, LLM judge, and agentship.scorers plugin discovery."""

from __future__ import annotations

import pytest
from agentship.errors import AgentShipError
from agentship.spec import AgentSpec
from agentship_eval import (
    SCORERS,
    EvalCase,
    EvalDataset,
    ExactMatchScorer,
    JsonFieldsScorer,
    LLMJudgeScorer,
    RegexScorer,
    ScoreResult,
    resolve_scorer,
    run_eval,
)


def test_exact_match_scorer() -> None:
    case = EvalCase(id="e1", input="q", expected="Hello World")
    assert ExactMatchScorer().score(case, "  hello world  ").passed is True
    assert ExactMatchScorer(case_sensitive=True).score(case, "hello world").passed is False
    assert ExactMatchScorer().score(EvalCase(id="e2", input="q"), "anything").passed is None


def test_regex_scorer() -> None:
    case = EvalCase(id="r1", input="q", pattern=r"order #\d{3}")
    assert RegexScorer().score(case, "Confirmed order #427.").passed is True
    assert RegexScorer().score(case, "Confirmed order #42.").passed is False
    bad = RegexScorer().score(EvalCase(id="r2", input="q", pattern="[invalid"), "x")
    assert bad.passed is False and "invalid regex" in (bad.reason or "")


def test_json_fields_scorer_handles_raw_and_fenced_json() -> None:
    case = EvalCase(id="j1", input="q", expected_json={"status": "ok", "count": 2})
    fenced = 'Result:\n```json\n{"status": "ok", "count": 2, "extra": true}\n```'
    assert JsonFieldsScorer().score(case, fenced).passed is True

    partial = JsonFieldsScorer().score(case, '{"status": "err", "count": 2}')
    assert partial.passed is False and partial.score == 0.5
    assert "status" in (partial.reason or "")

    assert JsonFieldsScorer().score(case, "not json at all").passed is False
    assert JsonFieldsScorer().score(case, "[1, 2, 3]").passed is False


async def test_llm_judge_scorer_callable_and_agent_spec() -> None:
    case = EvalCase(id="l1", input="2+2?", expected="4")
    json_judge = LLMJudgeScorer(
        judge_fn=lambda _: '{"passed": true, "score": 0.95, "reason": "correct"}'
    )
    res = await json_judge.score(case, "4")
    assert res.passed is True and res.score == 0.95 and res.reason == "correct"

    async def async_fail(_prompt: str) -> str:
        return "FAIL wrong answer"

    res_fail = await LLMJudgeScorer(judge_fn=async_fail).score(case, "5")
    assert res_fail.passed is False and res_fail.score == 0.0

    # Echo returns "echo: ..." which is unparseable -> fail-closed.
    echo_judge = resolve_scorer("llm_judge", judge_spec=AgentSpec(name="judge", engine="echo"))
    res_echo = await echo_judge.score(case, "4")
    assert res_echo.passed is False and "unparseable" in (res_echo.reason or "")


async def test_entry_point_discovery_and_custom_plugin_scorer() -> None:
    names = SCORERS.names()
    for expected in ("contains", "exact", "json_fields", "llm_judge", "regex"):
        assert expected in names

    with pytest.raises(AgentShipError, match="unknown scorer"):
        resolve_scorer("nonexistent")
    with pytest.raises(AgentShipError, match="requires either"):
        resolve_scorer("llm_judge")

    class LengthScorer:
        name = "min_len"

        def __init__(self, minimum: int = 3) -> None:
            self._min = minimum

        def score(self, case: EvalCase, output: str, *, trace=None) -> ScoreResult:
            ok = len(output) >= self._min
            return ScoreResult(self.name, ok, 1.0 if ok else 0.0)

    SCORERS.register("min_len", LengthScorer)
    spec = AgentSpec(name="echo-agent", engine="echo")
    ds = EvalDataset.from_cases([EvalCase(id="c1", input="hi", expected="echo: hi", pattern=r"^e")])
    report = await run_eval(
        spec,
        ds,
        scorers=[
            resolve_scorer("exact"),
            resolve_scorer("regex"),
            resolve_scorer("min_len", minimum=5),
        ],
    )
    assert report.passed_count == 1
    assert len(report.results[0].scores) == 3
