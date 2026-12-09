"""Tests for baseline-vs-variant experiments (single agent, multi-agent team, CLI)."""

from __future__ import annotations

from pathlib import Path

import pytest
from agentship.errors import AgentShipError
from agentship.eval import (
    EvalCase,
    EvalDataset,
    MemberOverride,
    RunOutcome,
    VariantOverride,
    apply_variant,
    load_variants,
    run_experiment,
)
from agentship.spec import AgentSpec, MemberSpec


def test_apply_variant_single_and_team_members() -> None:
    team = AgentSpec(
        name="triage",
        engine="echo",
        prompt="base",
        members=[
            MemberSpec(name="billing", prompt="billing v1", model="openai:gpt-4o-mini"),
            MemberSpec(name="tech", prompt="tech v1"),
        ],
    )
    variant = VariantOverride(
        name="billing-v2",
        prompt="tuned",
        params={"temperature": 0.2},
        members={"billing": MemberOverride(prompt="billing v2", model="openai:gpt-4o")},
    )
    updated = apply_variant(team, variant)
    assert updated.prompt == "tuned"
    assert updated.params is not None and updated.params.temperature == 0.2
    assert updated.members is not None
    assert updated.members[0].prompt == "billing v2"
    assert updated.members[0].model == "openai:gpt-4o"
    assert updated.members[1].prompt == "tech v1"
    # Baseline remains unmodified.
    assert team.prompt == "base" and team.members[0].prompt == "billing v1"

    with pytest.raises(AgentShipError, match="unknown team member"):
        apply_variant(
            team,
            VariantOverride(name="bad", members={"ghost": MemberOverride(prompt="x")}),
        )


async def test_run_experiment_tracks_deltas_and_works_offline_with_echo() -> None:
    ds = EvalDataset.from_cases(
        [
            EvalCase(id="c1", input="hello", expected="hello"),
            EvalCase(id="c2", input="world", expected="world"),
        ],
        name="greetings",
    )
    baseline = AgentSpec(name="assistant", engine="echo", prompt="v1")

    # 1. Offline echo execution with zero API keys.
    echo_exp = await run_experiment(baseline, ds, [VariantOverride(name="echo-v2", prompt="v2")])
    assert echo_exp.baseline.passed_count == 2
    assert echo_exp.variants[0].pass_rate_delta == 0.0
    assert "baseline" in echo_exp.format_table() and "echo-v2" in echo_exp.format_table()

    # 2. Fake runner showing improved & regressed cases plus cost/latency deltas.
    async def fake_runner(spec: AgentSpec, text: str) -> RunOutcome:
        if spec.prompt == "v1":
            return RunOutcome(
                output="hello" if text == "hello" else "miss",
                cost_usd=0.01,
                latency_ms=10.0,
            )
        return RunOutcome(
            output="world" if text == "world" else "miss",
            cost_usd=0.02,
            latency_ms=25.0,
        )

    exp = await run_experiment(
        baseline, ds, [VariantOverride(name="prompt-v2", prompt="v2")], runner=fake_runner
    )
    delta = exp.variants[0]
    assert delta.improved_cases == ("c2",)
    assert delta.regressed_cases == ("c1",)
    assert delta.cost_delta_usd == pytest.approx(0.02)
    assert delta.latency_delta_ms == pytest.approx(15.0)


def test_load_variants_validation(tmp_path: Path) -> None:
    variants_file = tmp_path / "variants.yaml"
    variants_file.write_text(
        "variants:\n"
        "  - name: concise\n"
        "    prompt: Be concise.\n"
        "    params:\n"
        "      temperature: 0.1\n",
        encoding="utf-8",
    )
    loaded = load_variants(variants_file)
    assert len(loaded) == 1 and loaded[0].name == "concise"

    dup_file = tmp_path / "dup.yaml"
    dup_file.write_text("- name: a\n- name: a\n", encoding="utf-8")
    with pytest.raises(AgentShipError, match="duplicate variant name"):
        load_variants(dup_file)
