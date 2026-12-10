"""CLI tests for ``agentship eval``."""

from __future__ import annotations

import json
from pathlib import Path

from agentship_cli.main import main
from click.testing import CliRunner


def _write_echo_spec(path: Path) -> Path:
    spec_path = path / "echo.yaml"
    spec_path.write_text("name: echo-eval\nengine: echo\n", encoding="utf-8")
    return spec_path


def _write_dataset(path: Path) -> Path:
    ds_path = path / "cases.jsonl"
    ds_path.write_text(
        '{"id": "c1", "input": "hello", "expected": "hello", "pattern": "^echo:"}\n'
        '{"id": "c2", "input": "world", "expected": "world", "pattern": "^echo:"}\n'
        '{"id": "c3", "input": "foo", "expected": "bar", "pattern": "^echo:"}\n',
        encoding="utf-8",
    )
    return ds_path


def test_eval_cli_table_and_json_output(tmp_path: Path) -> None:
    spec = _write_echo_spec(tmp_path)
    dataset = _write_dataset(tmp_path)
    out_file = tmp_path / "report.json"

    runner = CliRunner()
    res = runner.invoke(main, ["eval", str(spec), "--dataset", str(dataset)])
    assert res.exit_code == 0, res.output
    assert "echo-eval" in res.output
    assert "PASS" in res.output and "FAIL" in res.output

    res_json = runner.invoke(
        main,
        [
            "eval",
            str(spec),
            "--dataset",
            str(dataset),
            "--format",
            "json",
            "--output",
            str(out_file),
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert data["spec_name"] == "echo-eval"
    assert data["passed_count"] == 2
    assert data["scored_count"] == 3
    assert (
        json.loads(out_file.read_text(encoding="utf-8"))["dataset_version"]
        == (data["dataset_version"])
    )


def test_eval_cli_min_pass_rate_gate(tmp_path: Path) -> None:
    spec = _write_echo_spec(tmp_path)
    dataset = _write_dataset(tmp_path)
    runner = CliRunner()

    ok = runner.invoke(
        main,
        ["eval", str(spec), "--dataset", str(dataset), "--min-pass-rate", "0.6"],
    )
    assert ok.exit_code == 0

    fail = runner.invoke(
        main,
        ["eval", str(spec), "--dataset", str(dataset), "--min-pass-rate", "0.9"],
    )
    assert fail.exit_code == 1
    assert "Eval gate failed" in fail.output


def test_eval_cli_multiple_scorers_and_errors(tmp_path: Path) -> None:
    spec = _write_echo_spec(tmp_path)
    dataset = _write_dataset(tmp_path)
    runner = CliRunner()

    multi = runner.invoke(
        main,
        [
            "eval",
            str(spec),
            "--dataset",
            str(dataset),
            "--scorer",
            "contains",
            "--scorer",
            "regex",
            "--format",
            "json",
        ],
    )
    assert multi.exit_code == 0, multi.output
    parsed = json.loads(multi.output)
    assert len(parsed["results"][0]["scores"]) == 2

    bad_scorer = runner.invoke(
        main,
        ["eval", str(spec), "--dataset", str(dataset), "--scorer", "nope"],
    )
    assert bad_scorer.exit_code == 1
    assert "unknown scorer" in bad_scorer.output

    missing_ds = runner.invoke(
        main,
        ["eval", str(spec), "--dataset", str(tmp_path / "missing.jsonl")],
    )
    assert missing_ds.exit_code == 1
    assert "dataset not found" in missing_ds.output


def test_eval_cli_variants_experiment(tmp_path: Path) -> None:
    spec = _write_echo_spec(tmp_path)
    dataset = _write_dataset(tmp_path)
    variants_file = tmp_path / "variants.yaml"
    variants_file.write_text(
        "variants:\n  - name: concise\n    prompt: Be concise.\n",
        encoding="utf-8",
    )
    res = CliRunner().invoke(
        main,
        [
            "eval",
            str(spec),
            "--dataset",
            str(dataset),
            "--variants",
            str(variants_file),
            "--format",
            "json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["baseline"]["passed_count"] == 2
    assert data["variants"][0]["name"] == "concise"
    assert data["variants"][0]["pass_rate_delta"] == 0.0


def test_eval_cli_missing_eval_package_gives_install_hint(tmp_path: Path, monkeypatch) -> None:
    import sys

    spec = _write_echo_spec(tmp_path)
    dataset = _write_dataset(tmp_path)
    monkeypatch.setitem(sys.modules, "agentship_eval", None)

    res = CliRunner().invoke(main, ["eval", str(spec), "--dataset", str(dataset)])
    assert res.exit_code != 0
    assert 'pip install "agentship-sdk[eval]"' in res.output
