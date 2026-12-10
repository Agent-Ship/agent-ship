"""``agentship eval`` command: run an agent spec against a dataset offline or in CI."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import click
from agentship.errors import AgentShipError
from agentship.spec import load_spec


def _import_eval() -> Any:
    """Import ``agentship_eval`` lazily, or fail naming the install extra."""
    try:
        import agentship_eval
    except ImportError as exc:
        raise click.ClickException(
            'eval needs the eval package — pip install "agentship-sdk[eval]"'
        ) from exc
    return agentship_eval


def _build_scorers(eval_mod: Any, names: tuple[str, ...], judge_spec_path: str | None) -> list[Any]:
    judge_spec = load_spec(judge_spec_path) if judge_spec_path else None
    scorers: list[Any] = []
    for name in names:
        if name == "llm_judge":
            scorers.append(eval_mod.resolve_scorer(name, judge_spec=judge_spec))
        else:
            scorers.append(eval_mod.resolve_scorer(name))
    return scorers


@click.command(name="eval")
@click.argument("spec_file", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--dataset",
    "-d",
    "dataset_path",
    required=True,
    type=click.Path(dir_okay=False),
    help="Path to a .jsonl or .yaml evaluation dataset.",
)
@click.option(
    "--scorer",
    "-s",
    "scorer_names",
    multiple=True,
    default=("contains",),
    show_default=True,
    help="Scorer name from agentship.scorers (repeatable).",
)
@click.option(
    "--judge-spec",
    "judge_spec_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Agent spec YAML used as the judge when --scorer llm_judge is enabled.",
)
@click.option(
    "--variants",
    "variants_path",
    default=None,
    type=click.Path(dir_okay=False),
    help="YAML file of variant overrides to compare against the baseline spec.",
)
@click.option(
    "--min-pass-rate",
    "min_pass_rate",
    type=float,
    default=None,
    help="CI gate: exit non-zero if pass_rate is below this threshold (0.0–1.0).",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["table", "json"], case_sensitive=False),
    default="table",
    show_default=True,
    help="Report format printed to stdout.",
)
@click.option(
    "--output",
    "-o",
    "output_path",
    default=None,
    type=click.Path(dir_okay=False),
    help="Optional path to write the full JSON evaluation report.",
)
@click.option(
    "--env-file",
    "env_file",
    default=None,
    help="Load environment variables from this .env file (defaults to ./.env if present).",
)
@click.option("--debug", is_flag=True, help="Re-raise on failure so the full traceback is shown.")
def eval_cmd(
    spec_file: str,
    dataset_path: str,
    scorer_names: tuple[str, ...],
    judge_spec_path: str | None,
    variants_path: str | None,
    min_pass_rate: float | None,
    output_format: str,
    output_path: str | None,
    env_file: str | None,
    debug: bool,
) -> None:
    """Evaluate an agent YAML spec against a dataset and print a pass/cost/latency report."""
    from .main import load_env_for_run

    try:
        eval_mod = _import_eval()
        if min_pass_rate is not None and not (0.0 <= min_pass_rate <= 1.0):
            raise AgentShipError("--min-pass-rate must be between 0.0 and 1.0")

        load_env_for_run(env_file)
        spec = load_spec(spec_file)
        dataset = eval_mod.load_dataset(dataset_path)
        scorers = _build_scorers(eval_mod, scorer_names or ("contains",), judge_spec_path)

        if variants_path is not None:
            variants = eval_mod.load_variants(variants_path)
            report = asyncio.run(eval_mod.run_experiment(spec, dataset, variants, scorers=scorers))
            gate_reports = [("baseline", report.baseline)] + [
                (v.name, v.report) for v in report.variants
            ]
        else:
            report = asyncio.run(eval_mod.run_eval(spec, dataset, scorers=scorers))
            gate_reports = [(spec.name, report)]

        payload = json.dumps(report.to_dict(), indent=2)
        if output_path:
            Path(output_path).write_text(payload + "\n", encoding="utf-8")

        if output_format.lower() == "json":
            click.echo(payload)
        else:
            click.echo(report.format_table())

        if min_pass_rate is not None:
            failed = [
                (label, r.pass_rate)
                for label, r in gate_reports
                if not r.passed_threshold(min_pass_rate)
            ]
            if failed:
                detail = ", ".join(f"{label}={rate * 100:.1f}%" for label, rate in failed)
                click.echo(
                    f"Eval gate failed ({detail} < required {min_pass_rate * 100:.1f}%)",
                    err=True,
                )
                sys.exit(1)
    except click.ClickException:
        raise
    except AgentShipError as exc:
        if debug:
            raise
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    except Exception as exc:
        if debug:
            raise
        click.echo(f"Error: {exc} (run with --debug for the full traceback)", err=True)
        sys.exit(1)
