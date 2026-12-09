"""Read OTLP/JSON trace exports back into AgentShip's :class:`TraceView` span trees.

The input is the OTLP/JSON encoding of ``ExportTraceServiceRequest`` (``resourceSpans`` →
``scopeSpans`` → ``spans``): what the OpenTelemetry Collector's ``file`` exporter writes, one
request per line. Reading the standard wire format instead of a vendor export means the same file
works whichever backend (Phoenix, Langfuse, Opik) the agent also exports to, and nothing here
imports OpenTelemetry. ``test_otlp_reader_parity.py`` in ``agentship-observability`` proves the
reader rebuilds the tree the real OTel observer emitted.
"""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..errors import AgentShipError
from ..observability import SpanKind, SpanNode, TraceView, semconv


@dataclass(frozen=True)
class RecordedTrace:
    """One finished turn read from an export: its trace id and the rebuilt span tree."""

    trace_id: str
    view: TraceView

    @property
    def root_attrs(self) -> Mapping[str, Any]:
        """The root ``agent`` span's attributes (identity, status, captured input/output)."""
        return self.view.root.attrs


def _hex_id(value: str) -> str:
    """Normalise a span/trace id to lowercase hex.

    The OTLP/JSON spec encodes ids as hex, but protobuf's generic JSON mapping (what
    ``MessageToJson`` emits) encodes bytes as base64, and both are seen in the wild.
    """
    if value and all(c in "0123456789abcdefABCDEF" for c in value) and len(value) in (16, 32):
        return value.lower()
    try:
        return base64.b64decode(value, validate=True).hex()
    except (binascii.Error, ValueError):
        return value


def _any_value(value: Mapping[str, Any]) -> Any:
    """Decode an OTLP ``AnyValue`` into a plain Python value."""
    if "stringValue" in value:
        return value["stringValue"]
    if "boolValue" in value:
        return bool(value["boolValue"])
    if "intValue" in value:
        return int(value["intValue"])
    if "doubleValue" in value:
        return float(value["doubleValue"])
    if "arrayValue" in value:
        return tuple(_any_value(v) for v in value["arrayValue"].get("values", []))
    if "kvlistValue" in value:
        return {kv["key"]: _any_value(kv.get("value", {})) for kv in value["kvlistValue"]["values"]}
    if "bytesValue" in value:
        return value["bytesValue"]
    return None


def _kind_for(name: str) -> SpanKind:
    """Recover the semantic kind from the frozen span name (OTel's kind is too coarse)."""
    if name == semconv.SPAN_AGENT or name.startswith(semconv.SPAN_AGENT + " "):
        return SpanKind.AGENT
    if semconv.is_model_span(name):
        return SpanKind.LLM
    if name.startswith(semconv.TOOL_PREFIX):
        return SpanKind.TOOL
    return SpanKind.INTERNAL


def _status_for(status: Mapping[str, Any] | None) -> str:
    code = (status or {}).get("code", 0)
    return "error" if code in (2, "STATUS_CODE_ERROR") else "ok"


def _requests(text: str) -> Iterable[Mapping[str, Any]]:
    """Yield every ``ExportTraceServiceRequest`` in a file: one JSON document, or JSON lines."""
    stripped = text.strip()
    if not stripped:
        return
    try:
        doc = json.loads(stripped)
    except json.JSONDecodeError:
        doc = None
    if doc is not None:
        yield from doc if isinstance(doc, list) else [doc]
        return
    for lineno, line in enumerate(stripped.splitlines(), 1):
        if line.strip():
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise AgentShipError(f"line {lineno}: not OTLP/JSON: {exc}") from exc


def _build(span: Mapping[str, Any], children: Mapping[str | None, list]) -> SpanNode:
    name = span.get("name", "")
    return SpanNode(
        name=name,
        kind=_kind_for(name),
        attrs={a["key"]: _any_value(a.get("value", {})) for a in span.get("attributes", [])},
        status=_status_for(span.get("status")),
        children=tuple(
            _build(c, children) for c in children.get(_hex_id(span.get("spanId", "")), [])
        ),
    )


def read_otlp_json(source: str | Path | Mapping[str, Any]) -> list[RecordedTrace]:
    """Rebuild every trace in an OTLP/JSON export, one :class:`RecordedTrace` per root span.

    ``source`` is a path to an export file or an already-parsed request mapping. Spans are grouped
    by trace id and re-linked through ``parentSpanId``; children keep start-time order. A trace
    with several roots (a span whose parent is not in the file) yields one entry per root, so a
    partial export degrades to partial trees instead of failing.
    """
    if isinstance(source, Mapping):
        requests: Iterable[Mapping[str, Any]] = [source]
    else:
        requests = list(_requests(Path(source).read_text()))
    raw: dict[str, dict[str, Mapping[str, Any]]] = {}
    for request in requests:
        for resource_spans in request.get("resourceSpans", []):
            for scope_spans in resource_spans.get("scopeSpans", []):
                for span in scope_spans.get("spans", []):
                    trace_id = _hex_id(span.get("traceId", ""))
                    raw.setdefault(trace_id, {})[_hex_id(span.get("spanId", ""))] = span

    traces: list[RecordedTrace] = []
    for trace_id, spans in raw.items():
        children: dict[str | None, list[Mapping[str, Any]]] = {}
        for span in spans.values():
            parent = _hex_id(span.get("parentSpanId") or "") or None
            children.setdefault(parent if parent in spans else None, []).append(span)
        for group in children.values():
            group.sort(key=lambda s: int(s.get("startTimeUnixNano") or 0))
        traces.extend(
            RecordedTrace(trace_id=trace_id, view=TraceView(_build(root, children)))
            for root in children.get(None, [])
        )
    return traces
