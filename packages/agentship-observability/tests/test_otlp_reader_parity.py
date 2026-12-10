"""The OTLP/JSON reader rebuilds exactly the tree the real OTel observer emitted.

Spans go through the OTLP protobuf encoder (what an OTLP exporter sends a Collector) and protobuf's
JSON mapping, then back through ``agentship.learning.read_otlp_json``; the result must match the
tree a ``RecordingObserver`` captured for the same turn.
"""

from __future__ import annotations

from agentship.learning import examples_from_traces, read_otlp_json
from agentship.observability import RecordingObserver, semconv
from agentship.runtime import build_agent
from agentship.spec import AgentSpec
from agentship_observability import OTelObserver
from google.protobuf.json_format import MessageToDict
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


def _shape(node):
    return (node.name, node.kind, node.status, tuple(_shape(c) for c in node.children))


async def test_reader_matches_the_recording_observer_for_a_real_turn():
    spec = AgentSpec(name="hello", engine="echo")
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel = OTelObserver(provider, capture_content=True)
    recorder = RecordingObserver(capture_content=True)

    await build_agent(spec, observer=otel).run("hi", session_id="s1")
    await build_agent(spec, observer=recorder).run("hi", session_id="s1")

    request = MessageToDict(encode_spans(exporter.get_finished_spans()))
    (trace,) = read_otlp_json(request)
    (recorded,) = recorder.roots
    assert _shape(trace.view.root) == _shape(recorded)
    assert trace.root_attrs[semconv.OI_INPUT_VALUE] == "hi"
    assert trace.root_attrs[semconv.THREAD_ID] == recorded.attrs[semconv.THREAD_ID]
    assert trace.trace_id == format(exporter.get_finished_spans()[0].context.trace_id, "032x")

    (example,) = examples_from_traces([trace])
    assert example.input == "hi" and example.recorded_output == "echo: hi"
