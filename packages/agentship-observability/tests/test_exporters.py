"""Exporter builders resolve the right endpoints and auth headers (P07 · C4).

Each builder reads its endpoint/keys from the environment and returns an OTel ``SpanProcessor``
wrapping an ``OTLPSpanExporter``. These tests reach through the processor to the exporter's
``_endpoint``, and through ``_headers`` below for the headers, to prove the config maps to the
right wire target — without any network.
"""

from __future__ import annotations

import base64

import pytest
from agentship.errors import CapabilityError
from agentship_observability.config import ObservabilityConfig
from agentship_observability.exporters import build_processor
from agentship_observability.exporters import opik as opik_mod
from agentship_observability.exporters import otlp as otlp_mod
from agentship_observability.exporters import phoenix as phoenix_mod


def _exporter(processor):
    """Reach the underlying span exporter through a processor (attr name varies by version)."""
    return getattr(processor, "span_exporter", None) or processor._exporter


def _headers(exporter) -> dict[str, str]:
    """The exporter's outgoing headers, keyed in lower case.

    Where these live moved in ``opentelemetry-exporter-otlp-proto-http`` 1.45: the exporter
    grew an inner ``_client`` that owns the transport, and the headers went with it, so
    ``exporter._headers`` raises ``AttributeError`` on 1.45+. We support both, the same way
    ``_exporter`` above already absorbs a processor attribute rename.

    1.45 also normalises header names to lower case, so this does too and callers compare
    against lower-cased keys. That is the right comparison regardless of version: HTTP header
    names are case-insensitive (RFC 9110 §5.1), so the casing a builder happens to pass is
    not a property worth asserting on.
    """
    raw = getattr(exporter, "_headers", None)
    if raw is None:
        raw = exporter._client._headers
    return {name.lower(): value for name, value in raw.items()}


def test_console_needs_no_backend() -> None:
    """The console exporter builds with no env and no endpoint — the offline-safe default."""
    processor = build_processor("console", ObservabilityConfig())
    assert processor is not None


def test_phoenix_uses_env_endpoint(monkeypatch) -> None:
    """Phoenix points at ``PHOENIX_COLLECTOR_ENDPOINT`` when set, else the local default."""
    monkeypatch.delenv("PHOENIX_COLLECTOR_ENDPOINT", raising=False)
    default = _exporter(build_processor("phoenix", ObservabilityConfig()))
    assert default._endpoint == phoenix_mod.DEFAULT_ENDPOINT

    monkeypatch.setenv("PHOENIX_COLLECTOR_ENDPOINT", "http://phoenix.internal:6006/v1/traces")
    custom = _exporter(build_processor("phoenix", ObservabilityConfig()))
    assert custom._endpoint == "http://phoenix.internal:6006/v1/traces"


def test_langfuse_builds_endpoint_and_basic_auth(monkeypatch) -> None:
    """Langfuse targets ``${host}/api/public/otel/v1/traces`` with a Basic-auth header from keys."""
    monkeypatch.setenv("LANGFUSE_HOST", "https://lf.example.com")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-1")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-2")
    exporter = _exporter(build_processor("langfuse", ObservabilityConfig()))
    assert exporter._endpoint == "https://lf.example.com/api/public/otel/v1/traces"
    expected = "Basic " + base64.b64encode(b"pk-1:sk-2").decode()
    assert _headers(exporter)["authorization"] == expected


def test_langsmith_builds_endpoint_and_api_key_header(monkeypatch) -> None:
    """LangSmith targets its OTLP endpoint with an ``x-api-key`` header from the env."""
    monkeypatch.delenv("LANGSMITH_OTEL_ENDPOINT", raising=False)
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-key")
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    exporter = _exporter(build_processor("langsmith", ObservabilityConfig()))
    assert exporter._endpoint.endswith("/otel/v1/traces")
    assert _headers(exporter)["x-api-key"] == "ls-key"


def test_opik_defaults_to_local_and_needs_no_auth(monkeypatch) -> None:
    """Self-hosted Opik targets the local server with no auth headers — the keyless default."""
    for name in ("OPIK_OTEL_ENDPOINT", "OPIK_API_KEY", "OPIK_WORKSPACE", "OPIK_PROJECT_NAME"):
        monkeypatch.delenv(name, raising=False)
    exporter = _exporter(build_processor("opik", ObservabilityConfig()))
    assert exporter._endpoint == opik_mod.DEFAULT_ENDPOINT
    assert "authorization" not in _headers(exporter)


def test_opik_cloud_sends_auth_and_workspace_headers(monkeypatch) -> None:
    """With cloud env set, Opik carries the API key, workspace and project headers Comet expects."""
    monkeypatch.setenv(
        "OPIK_OTEL_ENDPOINT", "https://www.comet.com/opik/api/v1/private/otel/v1/traces"
    )
    monkeypatch.setenv("OPIK_API_KEY", "opik-key")
    monkeypatch.setenv("OPIK_WORKSPACE", "my-workspace")
    monkeypatch.setenv("OPIK_PROJECT_NAME", "agentship")
    exporter = _exporter(build_processor("opik", ObservabilityConfig()))
    assert exporter._endpoint.endswith("/otel/v1/traces")
    assert _headers(exporter)["authorization"] == "opik-key"
    assert _headers(exporter)["comet-workspace"] == "my-workspace"
    assert _headers(exporter)["projectname"] == "agentship"


def test_otlp_resolves_standard_otel_env_and_headers(monkeypatch) -> None:
    """Generic OTLP exporter reads standard ``OTEL_EXPORTER_OTLP_*`` variables."""
    for name in (
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_HEADERS",
    ):
        monkeypatch.delenv(name, raising=False)
    default = _exporter(build_processor("otlp", ObservabilityConfig()))
    assert default._endpoint == otlp_mod.DEFAULT_ENDPOINT

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://otel-collector:4318/")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-tenant=acme, authorization=Bearer tok")
    custom = _exporter(build_processor("otlp", ObservabilityConfig()))
    assert custom._endpoint == "http://otel-collector:4318/v1/traces"
    assert _headers(custom)["x-tenant"] == "acme"
    assert _headers(custom)["authorization"] == "Bearer tok"

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://traces.internal:4318/custom")
    explicit = _exporter(build_processor("otlp", ObservabilityConfig()))
    assert explicit._endpoint == "http://traces.internal:4318/custom"


def test_unknown_exporter_raises_capability_error() -> None:
    """An unregistered exporter name fails fast, listing the known names."""
    with pytest.raises(CapabilityError) as excinfo:
        build_processor("splunk", ObservabilityConfig())
    assert "splunk" in str(excinfo.value)
    assert "console" in str(excinfo.value)
