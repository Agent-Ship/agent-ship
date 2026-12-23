"""Parity guard: the vendor-free RecordingObserver builds the same tree as the OTel pipeline.

``RecordingObserver`` lives in ``agentship-core`` and captures spans in memory with no OpenTelemetry
dependency — the kernel is vendor-free by contract, and offline verifiers (P12) plus the base
install must record traces without a collector. It is therefore *not* OTel's InMemorySpanExporter
(core cannot import OTel) and it emits our own ``SpanNode``/``TraceView`` shape.

The risk in keeping a second capture path is drift: the in-memory double could diverge from what
the production OTel observer actually records. This guard runs the same interaction through both and
asserts they agree on tree structure (span names + parent→child nesting) and on the model span's
key semantic-convention attributes. So the vendor-free double stays a faithful stand-in for the
real pipeline, and any divergence fails CI instead of misleading an offline verifier.
"""

from __future__ import annotations

from collections.abc import Iterator

from agentship.observability import RecordingObserver, SpanKind, Usage, semconv
from agentship.observability.trace_view import SpanNode
from agentship_observability import OTelObserver
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


def _wire(key: str) -> str:
    """The wire key: custom keys are namespaced so Opik files them as metadata."""
    passthrough = ("input.", "output.", "gen_ai.", "opik.")
    if key in ("input", "output", "thread_id") or key.startswith(passthrough):
        return key
    return "opik.metadata." + key


_USAGE = Usage(
    model="openai/gpt-4o-mini",
    provider="openai",
    input_tokens=3,
    output_tokens=4,
    cost_usd=0.0001,
    latency_ms=5,
    finish_reasons=["stop"],
    response_model="gpt-4o-mini",
)

# The attributes an offline verifier (P12) reads off a model span; both observers must set them.
_MODEL_ATTR_KEYS = (
    semconv.GEN_AI_SYSTEM,
    semconv.GEN_AI_USAGE_INPUT_TOKENS,
    semconv.GEN_AI_USAGE_OUTPUT_TOKENS,
    semconv.GEN_AI_RESPONSE_FINISH_REASONS,
    semconv.AS_LATENCY_MS,
    semconv.AS_COST_USD,
)


def _run(observer) -> None:
    """Drive one representative interaction: agent → node → model with usage stamped."""
    with observer.span("agent", SpanKind.AGENT):
        with observer.span("node.chat", SpanKind.INTERNAL):
            with observer.span("model", SpanKind.LLM):
                observer.on_model(_USAGE)


def _run_via_start_span(observer) -> None:
    """Drive the same tree through the manual ``start_span`` path the LangChain callback uses.

    The callback never holds a ``with`` block: it opens each span on a *start* event, links it to
    its parent explicitly, and closes it on the matching *end* event. This mirrors that ordering
    (parent still open while children run, closed last) so the guard proves both observers nest the
    callback-built tree identically — the exact path P07 traces run through in production.
    """
    from agentship.observability import usage_attributes

    agent = observer.start_span("agent", SpanKind.AGENT)
    node = observer.start_span("node.chat", SpanKind.INTERNAL, parent=agent)
    model = observer.start_span("model", SpanKind.LLM, parent=node)
    model.set_attributes(usage_attributes(_USAGE))
    model.end()
    node.end()
    agent.end()


def _recording_edges(root: SpanNode) -> list[tuple[str, str]]:
    """Flatten a captured tree into sorted (parent_name, name) edges (root parent = '')."""

    def walk(node: SpanNode, parent: str) -> Iterator[tuple[str, str]]:
        yield (parent, node.name)
        for child in node.children:
            yield from walk(child, node.name)

    return sorted(walk(root, ""))


def _otel_edges(exporter: InMemorySpanExporter) -> list[tuple[str, str]]:
    """Flatten exported OTel spans into the same (parent_name, name) edge form."""
    spans = exporter.get_finished_spans()
    name_by_id = {span.context.span_id: span.name for span in spans}
    return sorted(
        (name_by_id.get(span.parent.span_id) if span.parent else "", span.name) for span in spans
    )


def test_span_tree_structure_matches() -> None:
    """Both observers produce the identical span-name nesting for the same interaction."""
    recording = RecordingObserver()
    _run(recording)

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    _run(OTelObserver(provider))

    assert _recording_edges(recording.trace_view().root) == _otel_edges(exporter)


def test_start_span_tree_structure_matches() -> None:
    """The manual ``start_span`` path (the LangChain callback's) nests identically on both."""
    recording = RecordingObserver()
    _run_via_start_span(recording)

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    _run_via_start_span(OTelObserver(provider))

    assert _recording_edges(recording.trace_view().root) == _otel_edges(exporter)


def test_start_span_model_attributes_match() -> None:
    """The callback stamps ``usage_attributes`` directly on the span; both observers agree."""
    recording = RecordingObserver()
    _run_via_start_span(recording)
    rec_model = next(iter(recording.trace_view().model_spans()))

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    _run_via_start_span(OTelObserver(provider))
    otel_model = next(s for s in exporter.get_finished_spans() if s.name == "model")

    for key in _MODEL_ATTR_KEYS:
        assert key in rec_model.attrs, f"RecordingObserver dropped {key}"
        assert _wire(key) in otel_model.attributes, f"OTelObserver dropped {key}"
        assert list(_as_list(rec_model.attrs[key])) == list(
            _as_list(otel_model.attributes[_wire(key)])
        )


def test_model_span_attributes_match() -> None:
    """Both observers stamp the same semantic-convention keys/values on the model span."""
    recording = RecordingObserver()
    _run(recording)
    rec_model = next(iter(recording.trace_view().model_spans()))

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    _run(OTelObserver(provider))
    otel_model = next(s for s in exporter.get_finished_spans() if s.name == "model")

    for key in _MODEL_ATTR_KEYS:
        assert key in rec_model.attrs, f"RecordingObserver dropped {key}"
        assert _wire(key) in otel_model.attributes, f"OTelObserver dropped {key}"
        # finish_reasons is a list on our node but an immutable tuple on the OTel span.
        assert list(_as_list(rec_model.attrs[key])) == list(
            _as_list(otel_model.attributes[_wire(key)])
        )


def _as_list(value: object) -> list:
    """Normalise a scalar or sequence attribute to a list for cross-observer comparison."""
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]
