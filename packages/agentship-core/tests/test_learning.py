"""Continual-learning loop: OTLP traces -> dataset -> candidate -> gate -> approval -> promotion."""

from __future__ import annotations

import pytest
from agentship.learning import (
    read_otlp_json,
)
from agentship.observability import SpanKind, semconv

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
            "name": f"agent {agent}",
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
            "name": "tool.search",
            "startTimeUnixNano": "3",
        },
    ]


def _export(*turns):
    spans = [s for t in turns for s in t]
    return {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}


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
