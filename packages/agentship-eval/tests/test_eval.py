"""Tests for agentship_eval datasets and offline runner."""

from __future__ import annotations

from pathlib import Path

import pytest
from agentship.errors import AgentShipError
from agentship.spec import AgentSpec
from agentship_eval import EvalCase, EvalDataset, RunOutcome, load_dataset, run_eval


def test_load_dataset_jsonl_and_yaml_produce_identical_versions(tmp_path: Path) -> None:
    jsonl = tmp_path / "cases.jsonl"
    jsonl.write_text(
        '{"id": "c1", "input": "hello", "expected": "hello"}\n'
        '{"input": "world", "expected": "world"}\n',
        encoding="utf-8",
    )
    yml = tmp_path / "cases.yaml"
    yml.write_text(
        "name: cases\ncases:\n"
        "  - id: c1\n    input: hello\n    expected: hello\n"
        "  - input: world\n    expected: world\n",
        encoding="utf-8",
    )
    ds_jsonl = load_dataset(jsonl)
    ds_yaml = load_dataset(yml)
    assert ds_jsonl.cases[1].id == "case-002"
    assert ds_jsonl.version == ds_yaml.version
    assert len(ds_jsonl.version) == 16


def test_load_dataset_rejects_missing_and_empty(tmp_path: Path) -> None:
    with pytest.raises(AgentShipError, match="dataset not found"):
        load_dataset(tmp_path / "nope.jsonl")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(AgentShipError, match="no cases"):
        load_dataset(empty)


async def test_run_eval_offline_on_echo_engine() -> None:
    spec = AgentSpec(name="hello", engine="echo")
    ds = EvalDataset.from_cases(
        [
            EvalCase(id="c1", input="alpha", expected="alpha"),
            EvalCase(id="c2", input="beta", expected="beta"),
            EvalCase(id="c3", input="gamma", expected="delta"),
        ],
        name="smoke",
    )
    report = await run_eval(spec, ds)
    assert report.passed_count == 2
    assert report.scored_count == 3
    assert report.passed_threshold(0.6) is True
    assert report.passed_threshold(0.9) is False
    table = report.format_table()
    assert "hello" in table and "PASS" in table and "FAIL" in table


async def test_run_eval_isolates_runner_errors_and_sums_cost() -> None:
    spec = AgentSpec(name="fake", engine="echo")
    ds = EvalDataset.from_cases(
        [
            EvalCase(id="ok", input="good", expected="good"),
            EvalCase(id="boom", input="bad", expected="bad"),
        ]
    )

    async def flaky_runner(_spec: AgentSpec, text: str) -> RunOutcome:
        if text == "bad":
            raise RuntimeError("boom")
        return RunOutcome(output=f"reply: {text}", cost_usd=0.0025, latency_ms=12.0)

    report = await run_eval(spec, ds, runner=flaky_runner)
    assert report.passed_count == 1
    assert report.by_id()["boom"].passed is False
    assert report.by_id()["boom"].error == "boom"
    assert report.total_cost_usd == pytest.approx(0.0025)
