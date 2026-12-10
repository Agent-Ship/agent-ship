"""`agentship learn`: the whole loop from the command line, on the echo engine."""

from __future__ import annotations

import json
import sys

import yaml
from agentship_cli.main import main
from click.testing import CliRunner

TRACE = "0af7651916cd43dd8448eb211c80319c"


def _export():
    attrs = [
        {"key": "agentship.agent.name", "value": {"stringValue": "hello"}},
        {"key": "input.value", "value": {"stringValue": "hi"}},
        {"key": "output.value", "value": {"stringValue": "echo: hi"}},
    ]
    span = {"traceId": TRACE, "spanId": "a" * 16, "name": "agent hello", "attributes": attrs}
    return {"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}


def test_learn_loop_end_to_end(tmp_path):
    runner = CliRunner()
    spec = tmp_path / "hello.yaml"
    spec.write_text("name: hello\nengine: echo\nprompt: You are helpful.\n")
    traces = tmp_path / "traces.jsonl"
    traces.write_text(json.dumps(_export()) + "\n")
    feedback = tmp_path / "feedback.jsonl"
    feedback.write_text(json.dumps({"trace_id": TRACE, "rating": "up"}) + "\n")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("You are concise.")
    store = ["--store", str(tmp_path / "evo")]
    ds = str(tmp_path / "ds.jsonl")

    def ok(*args):
        result = runner.invoke(main, ["learn", *args])
        assert result.exit_code == 0, result.output
        return result.output

    out = ok("dataset", str(traces), "--feedback", str(feedback), "--out", ds, "--agent", "hello")
    assert "1 example(s), 1 scored" in out

    out = ok("propose", str(spec), "--prompt-file", str(prompt), "--rationale", "shorter", *store)
    revision = out.split("candidate ")[1].split()[0]

    strict = tmp_path / "policy.yaml"
    strict.write_text("min_pass_rate_delta: 0.5\n")
    failed = runner.invoke(
        main,
        ["learn", "evaluate", "hello", revision, "--dataset", ds, "--policy", str(strict), *store],
    )
    assert failed.exit_code == 1 and "gate failed" in failed.output
    refused = runner.invoke(
        main, ["learn", "approve", "hello", revision, "--by", "harshul", *store]
    )
    assert refused.exit_code == 1 and "failed its gate" in refused.output

    decision = json.loads(
        ok("evaluate", "hello", revision, "--dataset", ds, "--scorer", "exact", *store).split(
            "\n}"
        )[0]
        + "}"
    )
    assert decision["passed"] and decision["candidate_pass_rate"] == 1.0

    blocked = runner.invoke(main, ["learn", "promote", "hello", revision, "--by", "ci", *store])
    assert blocked.exit_code == 1 and "no human approval" in blocked.output

    ok("approve", "hello", revision, "--by", "harshul", *store)
    ok("promote", "hello", revision, "--by", "ci", "--write-to", str(spec), *store)
    assert yaml.safe_load(spec.read_text())["prompt"] == "You are concise."
    assert runner.invoke(main, ["run", str(spec), "--input", "hi"]).output.strip() == "echo: hi"

    history = ok("history", "hello", *store)
    assert "approved" in history and "* " in history

    ok("rollback", "hello", "--by", "harshul", "--write-to", str(spec), *store)
    assert yaml.safe_load(spec.read_text())["prompt"] == "You are helpful."
    events = [e["event"] for e in json.loads(ok("history", "hello", "--json", *store))]
    assert events[-1] == "rolled_back"


def test_propose_needs_a_change(tmp_path):
    spec = tmp_path / "hello.yaml"
    spec.write_text("name: hello\nengine: echo\n")
    result = CliRunner().invoke(main, ["learn", "propose", str(spec), "--store", str(tmp_path)])
    assert result.exit_code == 1 and "nothing to change" in result.output


def test_learn_names_the_install_when_the_package_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "agentship_learning", None)
    result = CliRunner().invoke(main, ["learn", "history", "hello"])
    assert result.exit_code == 1 and "agentship-sdk[learning]" in result.output


def test_unknown_store_scheme_is_a_clear_error(tmp_path):
    result = CliRunner().invoke(main, ["learn", "history", "hello", "--store", "pg://db"])
    assert result.exit_code == 1 and "no learning store 'pg'" in result.output
