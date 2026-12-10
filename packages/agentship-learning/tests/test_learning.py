"""The loop in-process: OTLP traces -> dataset -> candidate -> gate -> approval -> promotion."""

from __future__ import annotations

import pytest
import yaml
from agentship.errors import AgentShipError, SpecError
from agentship.observability import SpanKind, semconv
from agentship.spec import AgentSpec
from agentship_eval import RunOutcome, run_eval
from agentship_learning import (
    Dataset,
    Evolution,
    Example,
    Feedback,
    FileStore,
    GatePolicy,
    apply_overlay,
    compare,
    examples_from_traces,
    open_store,
    read_otlp_json,
    revision_id,
)

TRACE_A = "0af7651916cd43dd8448eb211c80319c"
TRACE_B = "1bf7651916cd43dd8448eb211c80319d"


def _s(key, value):
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    return {"key": key, "value": {"stringValue": value}}


def _turn(trace_id, root_id, text, output, *, status=0, agent="helper", cost=0.002):
    return [
        {
            "traceId": trace_id,
            "spanId": root_id,
            "name": semconv.agent_span(agent),
            "startTimeUnixNano": "1",
            "status": {"code": status},
            "attributes": [
                _s(semconv.AS_AGENT_NAME, agent),
                _s(semconv.THREAD_ID, f"t-{root_id}"),
                _s(semconv.OI_INPUT_VALUE, text),
                _s(semconv.OI_OUTPUT_VALUE, output),
            ],
        },
        {
            "traceId": trace_id,
            "spanId": root_id[:-1] + "f",
            "parentSpanId": root_id,
            "name": "chat gpt-4o-mini",
            "startTimeUnixNano": "2",
            "attributes": [
                _s(semconv.GEN_AI_REQUEST_MODEL, "gpt-4o-mini"),
                _s(semconv.GEN_AI_USAGE_INPUT_TOKENS, 12),
                _s(semconv.AS_COST_USD, cost),
            ],
        },
        {
            "traceId": trace_id,
            "spanId": root_id[:-1] + "e",
            "parentSpanId": root_id,
            "name": semconv.tool_span("search"),
            "startTimeUnixNano": "3",
        },
    ]


def _export(*turns):
    spans = [s for t in turns for s in t]
    return {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}


def test_otlp_reader_accepts_legacy_span_names():
    turn = _turn(TRACE_A, "a" * 16, "hi", "echo: hi")
    turn[0]["name"], turn[2]["name"] = "agent helper", "tool.search"
    (trace,) = read_otlp_json(_export(turn))
    assert trace.view.root.kind is SpanKind.AGENT
    assert [c.kind for c in trace.view.root.children] == [SpanKind.LLM, SpanKind.TOOL]


def test_otlp_reader_rebuilds_the_span_tree():
    (trace,) = read_otlp_json(_export(_turn(TRACE_A, "a" * 16, "hi", "echo: hi")))
    root = trace.view.root
    assert trace.trace_id == TRACE_A
    assert root.kind is SpanKind.AGENT and root.status == "ok"
    assert [c.kind for c in root.children] == [SpanKind.LLM, SpanKind.TOOL]
    (model,) = trace.view.model_spans()
    assert model.attrs[semconv.GEN_AI_USAGE_INPUT_TOKENS] == 12
    assert model.attrs[semconv.AS_COST_USD] == pytest.approx(0.002)


def test_otlp_reader_accepts_json_lines_and_base64_ids(tmp_path):
    import base64
    import json

    turn = _turn(TRACE_A, "a" * 16, "hi", "echo: hi")
    for span in turn:
        for key in ("traceId", "spanId", "parentSpanId"):
            if key in span:
                span[key] = base64.b64encode(bytes.fromhex(span[key])).decode()
    path = tmp_path / "traces.jsonl"
    lines = [json.dumps(_export(turn)), json.dumps(_export(_turn(TRACE_B, "b" * 16, "x", "y")))]
    path.write_text("\n".join(lines))
    traces = read_otlp_json(path)
    assert {t.trace_id for t in traces} == {TRACE_A, TRACE_B}
    assert all(len(t.view.root.children) == 2 for t in traces)


def test_examples_join_feedback_and_skip_unreplayable_turns():
    export = _export(
        _turn(TRACE_A, "a" * 16, "hi", "echo: hi"),
        _turn(TRACE_B, "b" * 16, "refund?", "boom", status=2),
        _turn("2" * 32, "c" * 16, "", "no input captured"),
        _turn("3" * 32, "d" * 16, "other", "x", agent="someone-else"),
    )
    traces = read_otlp_json(export)
    feedback = {
        TRACE_A: Feedback(trace_id=TRACE_A, rating="up"),
        TRACE_B: Feedback(trace_id=TRACE_B, rating="down", expected="30 days"),
    }
    examples = {e.id: e for e in examples_from_traces(traces, feedback, agent="helper")}
    assert set(examples) == {TRACE_A, TRACE_B}
    assert examples[TRACE_A].expected == "echo: hi"
    assert examples[TRACE_A].model == "gpt-4o-mini"
    assert examples[TRACE_B].expected == "30 days"
    assert examples_from_traces(traces, agent="helper")[0].expected is None


def test_dataset_version_is_content_addressed_and_round_trips(tmp_path):
    ds = Dataset(name="d", examples=(Example(id="1", input="hi", expected="echo: hi"),))
    path = tmp_path / "d.jsonl"
    ds.save(path)
    loaded = Dataset.load(path)
    assert loaded == ds and loaded.version == ds.version
    changed = Dataset(name="d", examples=(Example(id="1", input="hi", expected="other"),))
    assert changed.version != ds.version


def test_overlay_changes_only_tunable_fields():
    base = AgentSpec(name="a", engine="echo", prompt="old", params={"temperature": 0.2})
    cand = apply_overlay(base, {"prompt": "new", "params": {"max_tokens": 50}})
    assert cand.prompt == "new"
    assert cand.params.temperature == 0.2 and cand.params.max_tokens == 50
    assert revision_id(cand) != revision_id(base)
    assert revision_id(base) == revision_id(AgentSpec(**base.model_dump()))
    with pytest.raises(SpecError, match="engine"):
        apply_overlay(base, {"engine": "langgraph"})


def _dataset():
    return Dataset(
        name="d",
        examples=(
            Example(id="1", input="hi", expected="echo: hi"),
            Example(id="2", input="bye", expected="echo: bye"),
            Example(id="3", input="unscored"),
        ),
    )


async def test_evaluate_runs_the_real_runtime():
    report = await run_eval(AgentSpec(name="a", engine="echo"), _dataset().to_eval_dataset())
    assert report.pass_rate == 1.0
    assert report.scored_count == 2 and len(report.results) == 3


def _fake(answers):
    async def runner(spec, text):
        answer = answers[spec.prompt].get(text)
        if isinstance(answer, Exception):
            raise answer
        return RunOutcome(output=answer or "", cost_usd=0.01 if spec.prompt == "old" else 0.03)

    return runner


async def test_gate_blocks_regressions_and_cost_and_passes_improvements():
    runner = _fake(
        {
            "old": {"hi": "echo: hi", "bye": "nope"},
            "fixes": {"hi": "echo: hi", "bye": "echo: bye"},
            "breaks": {"hi": RuntimeError("down"), "bye": "echo: bye"},
        }
    )
    ds = _dataset().to_eval_dataset()
    base = await run_eval(AgentSpec(name="a", prompt="old"), ds, runner=runner)
    fixes = await run_eval(AgentSpec(name="a", prompt="fixes"), ds, runner=runner)
    breaks = await run_eval(AgentSpec(name="a", prompt="breaks"), ds, runner=runner)

    ok = compare(base, fixes, GatePolicy())
    assert ok.passed and ok.improvements == ("2",) and ok.candidate_pass_rate == 1.0

    bad = compare(base, breaks, GatePolicy())
    assert not bad.passed and bad.regressions == ("1",)
    assert breaks.by_id()["1"].error == "down"

    pricey = compare(base, fixes, GatePolicy(max_cost_ratio=2.0))
    assert not pricey.passed and "cost" in pricey.reasons[0]

    with pytest.raises(ValueError, match="different datasets"):
        other = await run_eval(
            AgentSpec(name="a", prompt="old"),
            Dataset(name="o", examples=_dataset().examples[:1]).to_eval_dataset(),
            runner=runner,
        )
        compare(other, fixes, GatePolicy())


async def test_store_requires_gate_then_human_approval_then_promotes(tmp_path):
    store = Evolution(FileStore(tmp_path / "evo"))
    base_spec = AgentSpec(name="helper", engine="echo", prompt="old")
    base = store.bootstrap(base_spec, by="ci")
    assert store.active("helper") == base
    assert store.bootstrap(base_spec, by="ci") == base

    cand_spec = apply_overlay(base_spec, {"prompt": "new"})
    cand = store.propose(cand_spec, parent=base, by="ci", rationale="clearer", overlay={"x": 1})
    with pytest.raises(AgentShipError, match="not been evaluated"):
        store.approve("helper", cand, by="harshul")

    ds = _dataset().to_eval_dataset()
    b = await run_eval(store.spec("helper", base), ds)
    c = await run_eval(store.spec("helper", cand), ds)

    failing = compare(b, c, GatePolicy(min_pass_rate_delta=0.5))
    store.record_evaluation("helper", cand, baseline=base, decision=failing, by="ci")
    with pytest.raises(AgentShipError, match="failed its gate"):
        store.approve("helper", cand, by="harshul")

    store.record_evaluation(
        "helper", cand, baseline=base, decision=compare(b, c, GatePolicy()), by="ci"
    )
    with pytest.raises(AgentShipError, match="no human approval"):
        store.promote("helper", cand, by="ci")
    with pytest.raises(AgentShipError, match="name the person"):
        store.approve("helper", cand, by=" ")
    store.approve("helper", cand, by="harshul", note="lgtm")

    target = tmp_path / "helper.yaml"
    event = store.promote("helper", cand, by="ci", write_to=target)
    assert event.parent == base and event.data["approved_by"] == "harshul"
    assert store.active("helper") == cand
    assert AgentSpec(**yaml.safe_load(target.read_text())).prompt == "new"

    store.rollback("helper", by="harshul", write_to=target)
    assert store.active("helper") == base
    assert AgentSpec(**yaml.safe_load(target.read_text())).prompt == "old"
    assert [e.event for e in store.history("helper")] == [
        "proposed",
        "promoted",
        "proposed",
        "evaluated",
        "evaluated",
        "approved",
        "promoted",
        "rolled_back",
    ]


async def test_a_promotion_invalidates_older_gate_runs(tmp_path):
    store = Evolution(open_store(str(tmp_path)))
    base_spec = AgentSpec(name="helper", engine="echo", prompt="old")
    base = store.bootstrap(base_spec, by="ci")
    one = store.propose(apply_overlay(base_spec, {"prompt": "1"}), parent=base, by="ci")
    two = store.propose(apply_overlay(base_spec, {"prompt": "2"}), parent=base, by="ci")
    ds = _dataset().to_eval_dataset()
    b = await run_eval(store.spec("helper", base), ds)
    for rev in (one, two):
        report = await run_eval(store.spec("helper", rev), ds)
        store.record_evaluation(
            "helper", rev, baseline=base, decision=compare(b, report, GatePolicy()), by="ci"
        )
        store.approve("helper", rev, by="harshul")
    store.promote("helper", one, by="ci")
    with pytest.raises(AgentShipError, match="evaluate it again"):
        store.promote("helper", two, by="ci")
    with pytest.raises(AgentShipError, match="no revision"):
        store.spec("helper", "deadbeef0000")


def test_open_store_resolves_backends_by_scheme(tmp_path):
    assert isinstance(open_store(str(tmp_path)), FileStore)
    assert open_store(f"file://{tmp_path}").root == tmp_path
    with pytest.raises(AgentShipError, match="no learning store 'postgres'"):
        open_store("postgres://db/evolution")
