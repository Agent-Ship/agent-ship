"""Tests for MCP Apps (SEP-1865) resource validation and per-turn output channel."""

from __future__ import annotations

import pytest
from agentship.engines.base import Engine, EngineCapabilities, Result
from agentship.mcp_apps import (
    MCP_APP_MIME_TYPE,
    MCPAppResource,
    emit_mcp_app,
    extract_ui_resource_uri,
)
from agentship.runtime import RunnableAgent
from agentship.spec import AgentSpec
from pydantic import ValidationError


def test_mcp_app_resource_validates_scheme_and_mime() -> None:
    res = MCPAppResource(
        uri="ui://charts/vitals",
        html="<div>ok</div>",
        server="vitals",
        tool="show_vitals",
        csp={"connectDomains": ["https://api.example"]},
    )
    wire = res.to_wire()
    assert wire["uri"] == "ui://charts/vitals"
    assert wire["mimeType"] == MCP_APP_MIME_TYPE
    assert wire["csp"] == {"connectDomains": ["https://api.example"]}

    with pytest.raises(ValidationError):
        MCPAppResource(uri="https://evil.example/app", html="<div/>")
    with pytest.raises(ValidationError):
        MCPAppResource(uri="ui://charts/vitals", mime_type="text/plain", html="<div/>")


def test_extract_ui_resource_uri_reads_meta_and_rejects_non_ui() -> None:
    assert (
        extract_ui_resource_uri({"_meta": {"ui": {"resourceUri": "ui://demo/panel"}}})
        == "ui://demo/panel"
    )
    assert extract_ui_resource_uri({"_meta": {"ui": {"resourceUri": "https://nope"}}}) is None
    assert extract_ui_resource_uri(None) is None


async def test_runtime_attaches_emitted_mcp_apps_to_result() -> None:
    class _Engine(Engine):
        name = "stub"
        capabilities = EngineCapabilities()

        def build(self, spec: AgentSpec, authored=None):
            return spec

        async def run(self, compiled, text, ctx):
            emit_mcp_app({"uri": "ui://demo/view", "html": "<p>Chart</p>", "tool": "chart"})
            return Result(output="Opened chart.")

    spec = AgentSpec(name="mcp-ui-agent")
    agent = RunnableAgent(spec, _Engine(), spec)
    result = await agent.run("show chart")
    assert result.output == "Opened chart."
    assert len(result.mcp_apps) == 1
    assert result.mcp_apps[0]["uri"] == "ui://demo/view"
