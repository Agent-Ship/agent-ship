"""Tests for the vendor-free eval kernel: datasets and offline runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from agentship.errors import AgentShipError
from agentship.eval import (
    ContainsScorer,
    EvalCase,
    EvalDataset,
    RunOutcome,
    load_dataset,
    resolve_scorer,
    run_eval,
)
from agentship.spec import AgentSpec


def test_load_dataset_jsonl_and_yaml_produce_deterministic_versions(tmp_path: Path) -> None:
    jsonl = tmp_path / "cases.jsonl"
    jsonl.write_text(
        json.dumps({"id": "c1", "input": "hi", "expected": "echo: hi"})
        + "\n"
        + json.dumps({"input": "bye", "expected": "echo: bye"})
        + "\n",
        encoding="utf-8",
    )
    ds_jsonl = load_dataset(jsonl)
    assert len(ds_jsonl.cases) == 2
    assert ds_jsonl.cases[1].id == "case-002"

    yml = tmp_path / "cases.yaml"
    yml.write_text(
        "name: greeting\ncases:\n"
        "  - id: c1\n    input: hi\n    expected: 'echo: hi'\n"
        "  - id: case-002\n    input: bye\n    expected: 'echo: bye'\n",
        encoding="utf-8",
    )
    ds_yaml = load_dataset(yml)
    assert ds_yaml.name == "greeting"
    assert ds_yaml.version == ds_jsonl.version


def test_load_dataset_rejects_missing_or_empty(tmp_path: Path) -> None:
    with pytest.raises(AgentShipError, match="not found"):
        load_dataset(tmp_path / "missing.jsonl")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(AgentShipError, match="no cases"):
        load_dataset(empty)


async def test_run_eval_offline_on_echo_and_threshold_gate() -> None:
    spec = AgentSpec(name="hello", engine="echo")
    ds = EvalDataset.from_cases(
        [
            EvalCase(id="c1", input="hi", expected="echo: hi"),
            EvalCase(id="c2", input="world", expected="world"),
            EvalCase(id="c3", input="x", expected="different"),
        ],
        name="smoke",
    )
    report = await run_eval(spec, ds, scorers=[resolve_scorer("contains")])
    assert report.passed_count == 2
    assert report.scored_count == 3
    assert report.passed_threshold(0.6) is True
    assert report.passed_threshold(0.9) is False
    assert "Pass rate: 2/3" in report.format_table()
    assert report.to_dict()["passed_count"] == 2


async def test_run_eval_handles_crashing_runner_and_fake_provider() -> None:
    spec = AgentSpec(name="fake", engine="echo")
    ds = EvalDataset.from_cases(
        [EvalCase(id="ok", input="a", expected="ok"), EvalCase(id="boom", input="b", expected="ok")]
    )

    async def fake_runner(_spec: AgentSpec, text: str) -> RunOutcome:
        if text == "b":
            raise RuntimeError("provider timeout")
        return RunOutcome(output="ok", cost_usd=0.005, latency_ms=12.0)

    report = await run_eval(spec, ds, scorers=[ContainsScorer()], runner=fake_runner)
    assert report.by_id()["ok"].passed is True
    assert report.by_id()["boom"].passed is False
    assert "provider timeout" in (report.by_id()["boom"].error or "")
    assert report.total_cost_usd == pytest.approx(0.005)
