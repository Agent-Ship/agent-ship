"""``agentship learn``: dataset -> propose -> evaluate -> approve -> promote -> rollback.

Needs the optional ``agentship-learning`` package; each command imports it lazily.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import click
import yaml
from agentship.errors import AgentShipError
from agentship.spec import load_spec

_MISSING = 'agentship learn needs the learning package: pip install "agentship-sdk[learning]"'

_STORE = click.option(
    "--store",
    default=".agentship/evolution",
    show_default=True,
    help="A directory, or <scheme>://... for an installed learning-store plugin.",
)


def _fail(exc: Exception) -> None:
    raise click.ClickException(str(exc)) from exc


def _evolution(store: str):
    from agentship_learning import Evolution, open_store

    try:
        return Evolution(open_store(store))
    except AgentShipError as exc:
        _fail(exc)


@click.group()
def learn() -> None:
    """Evolve an agent from its production traces, behind an eval gate and human approval."""
    try:
        import agentship_learning  # noqa: F401
    except ImportError as exc:
        raise click.ClickException(_MISSING) from exc


@learn.command()
@click.argument("otlp_file", type=click.Path(exists=True, dir_okay=False))
@click.option("--out", required=True, help="Dataset file to write (JSON lines).")
@click.option("--feedback", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--agent", default=None, help="Keep only turns of this agent.")
@click.option("--name", default=None, help="Dataset name (defaults to the --out file stem).")
def dataset(
    otlp_file: str, out: str, feedback: str | None, agent: str | None, name: str | None
) -> None:
    """Build a dataset from an OTLP/JSON trace export (an OTel Collector file exporter's output).

    Only turns recorded with observability.capture_content: true carry the input to replay.
    """
    from agentship_learning import Dataset, examples_from_traces, load_feedback, read_otlp_json

    try:
        traces = read_otlp_json(otlp_file)
        fb = load_feedback(feedback) if feedback else None
        examples = examples_from_traces(traces, fb, agent=agent)
    except AgentShipError as exc:
        _fail(exc)
    ds = Dataset(name=name or Path(out).stem, examples=tuple(examples))
    ds.save(out)
    click.echo(
        f"{len(traces)} trace(s) -> {len(ds.examples)} example(s), {len(ds.scored)} scored; "
        f"dataset {ds.name}@{ds.version} written to {out}"
    )


@learn.command()
@click.argument("spec_file", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--overlay",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="YAML mapping of prompt/model/params/skills changes.",
)
@click.option("--model", default=None, help="Shortcut for an overlay that changes the model.")
@click.option(
    "--prompt-file",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Shortcut for an overlay that replaces the prompt with this file's text.",
)
@click.option("--rationale", default=None, help="Why this candidate (kept in the ledger).")
@click.option("--by", default="cli", show_default=True)
@_STORE
def propose(
    spec_file: str,
    overlay: str | None,
    model: str | None,
    prompt_file: str | None,
    rationale: str | None,
    by: str,
    store: str,
) -> None:
    """Register a candidate: the active revision with the overlay applied.

    The first call records SPEC_FILE itself as the active baseline.
    """
    from agentship_learning import apply_overlay

    changes: dict = yaml.safe_load(Path(overlay).read_text()) if overlay else {}
    if not isinstance(changes, dict):
        raise click.ClickException("--overlay must be a YAML mapping")
    if model:
        changes["model"] = model
    if prompt_file:
        changes["prompt"] = Path(prompt_file).read_text()
    if not changes:
        raise click.ClickException("nothing to change: pass --overlay, --model or --prompt-file")
    evo = _evolution(store)
    try:
        spec = load_spec(spec_file)
        parent = evo.bootstrap(spec, by=by)
        candidate = apply_overlay(evo.spec(spec.name, parent), changes)
        revision = evo.propose(
            candidate, parent=parent, by=by, rationale=rationale, overlay=changes
        )
    except AgentShipError as exc:
        _fail(exc)
    click.echo(f"{spec.name}: candidate {revision} (parent {parent})")


@learn.command(name="evaluate")
@click.argument("agent")
@click.argument("revision")
@click.option(
    "--dataset", "dataset_file", required=True, type=click.Path(exists=True, dir_okay=False)
)
@click.option(
    "--policy",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="YAML GatePolicy (min_scored, max_regressions, min_pass_rate_delta, max_cost_ratio).",
)
@click.option(
    "--scorer",
    "scorer_names",
    multiple=True,
    default=("contains",),
    show_default=True,
    help="An agentship.scorers name; repeat to require several.",
)
@click.option("--by", default="cli", show_default=True)
@_STORE
def evaluate_cmd(
    agent: str,
    revision: str,
    dataset_file: str,
    policy: str | None,
    scorer_names: tuple[str, ...],
    by: str,
    store: str,
) -> None:
    """Replay the dataset against the active revision and REVISION, then apply the gate.

    Exits non-zero when the gate fails, so a pipeline can stop there.
    """
    from agentship_eval import resolve_scorer, run_eval
    from agentship_learning import Dataset, GatePolicy, compare

    evo = _evolution(store)
    try:
        baseline = evo.active(agent)
        if baseline is None:
            raise AgentShipError(f"agent {agent!r} has no active revision; run `propose` first")
        ds = Dataset.load(dataset_file).to_eval_dataset()
        scorers = [resolve_scorer(name) for name in scorer_names]
        gate = (
            GatePolicy(**(yaml.safe_load(Path(policy).read_text()) or {}))
            if policy
            else GatePolicy()
        )
        base_report = asyncio.run(run_eval(evo.spec(agent, baseline), ds, scorers=scorers))
        cand_report = asyncio.run(run_eval(evo.spec(agent, revision), ds, scorers=scorers))
        decision = compare(base_report, cand_report, gate)
        evo.record_evaluation(agent, revision, baseline=baseline, decision=decision, by=by)
    except AgentShipError as exc:
        _fail(exc)
    click.echo(json.dumps(decision.to_dict(), indent=2))
    if not decision.passed:
        raise click.ClickException(f"gate failed for {revision}")


@learn.command()
@click.argument("agent")
@click.argument("revision")
@click.option("--by", required=True, help="The person approving (recorded in the ledger).")
@click.option("--note", default=None)
@_STORE
def approve(agent: str, revision: str, by: str, note: str | None, store: str) -> None:
    """Approve REVISION for promotion; refused unless its latest gate run passed."""
    try:
        _evolution(store).approve(agent, revision, by=by, note=note)
    except AgentShipError as exc:
        _fail(exc)
    click.echo(f"{agent}: {revision} approved by {by}")


@learn.command()
@click.argument("agent")
@click.argument("revision")
@click.option("--by", required=True)
@click.option(
    "--write-to",
    type=click.Path(dir_okay=False),
    default=None,
    help="Spec YAML to overwrite with the promoted revision.",
)
@_STORE
def promote(agent: str, revision: str, by: str, write_to: str | None, store: str) -> None:
    """Make REVISION active; needs a passing gate run and an approval after it."""
    try:
        event = _evolution(store).promote(agent, revision, by=by, write_to=write_to)
    except AgentShipError as exc:
        _fail(exc)
    click.echo(f"{agent}: {event.parent} -> {revision}")


@learn.command()
@click.argument("agent")
@click.option("--by", required=True)
@click.option("--write-to", type=click.Path(dir_okay=False), default=None)
@_STORE
def rollback(agent: str, by: str, write_to: str | None, store: str) -> None:
    """Re-activate the revision that was active before the current one."""
    try:
        event = _evolution(store).rollback(agent, by=by, write_to=write_to)
    except AgentShipError as exc:
        _fail(exc)
    click.echo(f"{agent}: {event.parent} -> {event.revision}")


@learn.command()
@click.argument("agent")
@click.option("--json", "as_json", is_flag=True)
@_STORE
def history(agent: str, as_json: bool, store: str) -> None:
    """Show AGENT's ledger: every proposal, gate run, approval and promotion."""
    evo = _evolution(store)
    events = evo.history(agent)
    if as_json:
        click.echo(json.dumps([e.model_dump(exclude_none=True) for e in events], indent=2))
        return
    active = evo.active(agent)
    for e in events:
        mark = "*" if e.revision == active and e.event in ("promoted", "rolled_back") else " "
        extra = ""
        if e.event == "evaluated":
            extra = "PASS" if e.data.get("passed") else "FAIL"
            extra += f" {e.data.get('candidate_pass_rate')} vs {e.data.get('baseline_pass_rate')}"
        click.echo(f"{mark} {e.at} {e.event:<11} {e.revision} {e.by or ''} {extra}".rstrip())
