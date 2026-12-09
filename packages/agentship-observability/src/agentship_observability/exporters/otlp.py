"""Generic OTLP/HTTP exporter — points at any OpenTelemetry Collector (issue #109).

Reads the standard OpenTelemetry environment variables so a self-hosted Kubernetes deployment
(or any local OTel Collector) receives AgentShip spans with zero vendor-specific configuration:

* ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`` — full traces URL (takes precedence).
* ``OTEL_EXPORTER_OTLP_ENDPOINT`` — collector base URL; ``/v1/traces`` is appended unless present.
* ``OTEL_EXPORTER_OTLP_HEADERS`` — optional comma-separated ``key=value`` headers.
"""

from __future__ import annotations

import os

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanProcessor

from ..config import ObservabilityConfig

#: Standard OTLP/HTTP traces endpoint on a local OpenTelemetry Collector.
DEFAULT_ENDPOINT = "http://localhost:4318/v1/traces"


def _resolve_endpoint() -> str:
    """Resolve the OTLP/HTTP traces URL from standard ``OTEL_EXPORTER_OTLP_*`` env vars."""
    traces = os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "").strip()
    if traces:
        return traces
    base = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip().rstrip("/")
    if not base:
        return DEFAULT_ENDPOINT
    if base.endswith("/v1/traces"):
        return base
    return f"{base}/v1/traces"


def _parse_headers(raw: str) -> dict[str, str] | None:
    """Parse ``OTEL_EXPORTER_OTLP_HEADERS`` (``k=v,k2=v2``) into a dict, or ``None`` if empty."""
    headers: dict[str, str] = {}
    for item in raw.split(","):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        key, value = key.strip(), value.strip()
        if key:
            headers[key] = value
    return headers or None


def build(config: ObservabilityConfig) -> SpanProcessor:
    """Build a batched OTLP/HTTP processor pointed at an OpenTelemetry Collector."""
    endpoint = _resolve_endpoint()
    headers = _parse_headers(os.getenv("OTEL_EXPORTER_OTLP_HEADERS", ""))
    return BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, headers=headers))
