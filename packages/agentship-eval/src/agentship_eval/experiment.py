"""Baseline-vs-variant experiment runner for single agents and multi-agent teams."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from agentship.errors import AgentShipError
from agentship.spec import AgentSpec, MemberSpec, ModelParams
from pydantic import BaseModel, ConfigDict, ValidationError

from .dataset import EvalDataset
from .runner import EvalReport, Runner, run_eval
from .scorers import Scorer


class MemberOverride(BaseModel):
    """Per-member override applied to a multi-agent team spec."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt: str | None = None
    model: str | None = None


class VariantOverride(BaseModel):
    """Declarative spec override compared against a baseline on the same dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    prompt: str | None = None
    model: str | None = None
    params: dict[str, Any] | None = None
    members: dict[str, MemberOverride] | None = None


def apply_variant(baseline: AgentSpec, override: VariantOverride) -> AgentSpec:
    """Return a validated copy of ``baseline`` with ``override`` applied."""
    updates: dict[str, Any] = {}
    if override.prompt is not None:
        updates["prompt"] = override.prompt
    if override.model is not None:
        updates["model"] = override.model
    if override.params is not None:
        merged = baseline.params.model_dump() if baseline.params else {}
        merged.update(override.params)
        try:
            updates["params"] = ModelParams.model_validate(merged)
        except ValidationError as exc:
            raise AgentShipError(
                f"invalid params override in variant {override.name!r}: {exc}"
            ) from exc

    if override.members is not None:
        if not baseline.members:
            raise AgentShipError(
                f"variant {override.name!r} specifies member overrides, "
                f"but spec {baseline.name!r} has no members"
            )
        by_name = {m.name: m for m in baseline.members}
        unknown = sorted(set(override.members) - set(by_name))
        if unknown:
            raise AgentShipError(
                f"variant {override.name!r} references unknown team member(s): {', '.join(unknown)}"
            )
        new_members: list[MemberSpec] = []
        for member in baseline.members:
            mo = override.members.get(member.name)
            if mo is None:
                new_members.append(member)
                continue
            m_updates = {k: v for k, v in mo.model_dump().items() if v is not None}
            new_members.append(member.model_copy(update=m_updates))
        updates["members"] = new_members

    data = baseline.model_dump()
    for key, val in updates.items():
        if key == "params" and isinstance(val, ModelParams):
            data[key] = val.model_dump()
        elif key == "members":
            data[key] = [m.model_dump() for m in val]
        else:
            data[key] = val
    try:
        return AgentSpec.model_validate(data)
    except ValidationError as exc:
        raise AgentShipError(f"variant {override.name!r} produced invalid spec: {exc}") from exc


def load_variants(path: str | Path) -> tuple[VariantOverride, ...]:
    """Load variant definitions from a YAML file (list or ``{variants: [...]}``)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise AgentShipError(f"variants file not found: {file_path}")
    try:
        raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise AgentShipError(f"invalid YAML in variants file {file_path}: {exc}") from exc

    if isinstance(raw, dict) and isinstance(raw.get("variants"), list):
        items = raw["variants"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise AgentShipError(
            f"variants file {file_path} must be a YAML list or mapping with a 'variants' list"
        )
    if not items:
        raise AgentShipError(f"variants file {file_path} contains no variants")

    variants: list[VariantOverride] = []
    seen: set[str] = set()
    for idx, item in enumerate(items, start=1):
        try:
            v = VariantOverride.model_validate(item)
        except ValidationError as exc:
            raise AgentShipError(f"invalid variant #{idx} in {file_path}: {exc}") from exc
        if v.name in seen:
            raise AgentShipError(f"duplicate variant name {v.name!r} in {file_path}")
        seen.add(v.name)
        variants.append(v)
    return tuple(variants)


@dataclass(frozen=True)
class VariantDelta:
    """Comparison of one variant's :class:`EvalReport` against the baseline."""

    name: str
    report: EvalReport
    pass_rate_delta: float
    cost_delta_usd: float
    latency_delta_ms: float
    improved_cases: tuple[str, ...]
    regressed_cases: tuple[str, ...]


@dataclass(frozen=True)
class ExperimentReport:
    """Baseline report plus delta comparisons for each evaluated variant."""

    dataset_name: str
    dataset_version: str
    baseline: EvalReport
    variants: tuple[VariantDelta, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "dataset_version": self.dataset_version,
            "baseline": self.baseline.to_dict(),
            "variants": [
                {
                    "name": v.name,
                    "pass_rate": round(v.report.pass_rate, 4),
                    "pass_rate_delta": round(v.pass_rate_delta, 4),
                    "total_cost_usd": round(v.report.total_cost_usd, 6),
                    "cost_delta_usd": round(v.cost_delta_usd, 6),
                    "mean_latency_ms": round(v.report.mean_latency_ms, 2),
                    "latency_delta_ms": round(v.latency_delta_ms, 2),
                    "improved_cases": list(v.improved_cases),
                    "regressed_cases": list(v.regressed_cases),
                    "report": v.report.to_dict(),
                }
                for v in self.variants
            ],
        }

    def format_table(self) -> str:
        """Render a side-by-side baseline-vs-variants comparison table."""
        header = (
            f"Experiment: {self.baseline.spec_name}  "
            f"Dataset: {self.dataset_name} ({self.dataset_version})"
        )
        lines = [
            header,
            f"{'VARIANT':<18} {'PASS':<10} {'DELTA':<10} {'COST':<12} {'LATENCY':<12} CHANGES",
            "-" * 76,
            (
                f"{'baseline':<18} "
                f"{self.baseline.passed_count}/{self.baseline.scored_count:<7} "
                f"{'—':<10} "
                f"${self.baseline.total_cost_usd:<11.4f} "
                f"{self.baseline.mean_latency_ms:<10.1f}ms -"
            ),
        ]
        for v in self.variants:
            sign = "+" if v.pass_rate_delta >= 0 else ""
            delta_str = f"{sign}{v.pass_rate_delta * 100:.1f}pp"
            changes = f"+{len(v.improved_cases)} / -{len(v.regressed_cases)}"
            lines.append(
                f"{v.name:<18} "
                f"{v.report.passed_count}/{v.report.scored_count:<7} "
                f"{delta_str:<10} "
                f"${v.report.total_cost_usd:<11.4f} "
                f"{v.report.mean_latency_ms:<10.1f}ms "
                f"{changes}"
            )
        return "\n".join(lines)


async def run_experiment(
    baseline: AgentSpec,
    dataset: EvalDataset,
    variants: Sequence[VariantOverride],
    *,
    scorers: Sequence[Scorer] | None = None,
    runner: Runner | None = None,
) -> ExperimentReport:
    """Evaluate ``baseline`` and each variant on ``dataset`` and compute case-level deltas."""
    base_report = await run_eval(baseline, dataset, scorers=scorers, runner=runner)
    base_by_id = base_report.by_id()
    deltas: list[VariantDelta] = []

    for override in variants:
        variant_spec = apply_variant(baseline, override)
        var_report = await run_eval(variant_spec, dataset, scorers=scorers, runner=runner)
        var_by_id = var_report.by_id()

        improved: list[str] = []
        regressed: list[str] = []
        for case_id, base_res in base_by_id.items():
            var_res = var_by_id.get(case_id)
            if var_res is None:
                continue
            if base_res.passed is False and var_res.passed is True:
                improved.append(case_id)
            elif base_res.passed is True and var_res.passed is False:
                regressed.append(case_id)

        deltas.append(
            VariantDelta(
                name=override.name,
                report=var_report,
                pass_rate_delta=var_report.pass_rate - base_report.pass_rate,
                cost_delta_usd=var_report.total_cost_usd - base_report.total_cost_usd,
                latency_delta_ms=var_report.mean_latency_ms - base_report.mean_latency_ms,
                improved_cases=tuple(improved),
                regressed_cases=tuple(regressed),
            )
        )

    return ExperimentReport(
        dataset_name=dataset.name,
        dataset_version=dataset.version,
        baseline=base_report,
        variants=tuple(deltas),
    )
