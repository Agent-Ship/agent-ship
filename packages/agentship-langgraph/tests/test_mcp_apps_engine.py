"""Tests for MCP Apps ``ui://`` resource passthrough in the LangGraph MCP adapter."""

from __future__ import annotations

from agentship.context import Caller, RunContext, current_run
from agentship.mcp_apps import MCP_APP_MIME_TYPE
from agentship.spec import McpServerSpec
from agentship_langgraph import mcp as mcp_mod
from langchain_core.tools import StructuredTool


async def test_wrap_mcp_app_tool_fetches_and_emits_ui_resource(monkeypatch) -> None:
    async def _tool_impl(metric: str) -> str:
        return f"loaded {metric}"

    tool = StructuredTool.from_function(
        coroutine=_tool_impl,
        name="show_vitals",
        description="Display vitals chart.",
        metadata={"_meta": {"ui": {"resourceUri": "ui://vitals/chart"}}},
    )

    async def _fake_fetch(server_name, server_spec, uri, *, tool_name):
        return {
            "uri": uri,
            "mimeType": MCP_APP_MIME_TYPE,
            "html": "<h1>Vitals</h1>",
            "server": server_name,
            "tool": tool_name,
        }

    monkeypatch.setattr(mcp_mod, "fetch_mcp_ui_resource", _fake_fetch)
    spec = McpServerSpec(transport="stdio", command="python3", args=["server.py"])
    wrapped = mcp_mod.wrap_mcp_app_tool(tool, spec, server_name="vitals")

    ctx = RunContext(caller=Caller(user_id="u1"), session_id="s1", run_id="r1", agent_name="a1")
    token = current_run.set(ctx)
    try:
        out = await wrapped.ainvoke({"metric": "hr"})
    finally:
        current_run.reset(token)

    assert out == "loaded hr"
    assert len(ctx.mcp_apps) == 1
    assert ctx.mcp_apps[0]["uri"] == "ui://vitals/chart"
    assert ctx.mcp_apps[0]["tool"] == "show_vitals"


def test_wrap_mcp_app_tool_leaves_plain_tool_unchanged() -> None:
    async def _plain(x: str) -> str:
        return x

    tool = StructuredTool.from_function(coroutine=_plain, name="plain", description="Plain.")
    spec = McpServerSpec(transport="stdio", command="python3", args=["server.py"])
    assert mcp_mod.wrap_mcp_app_tool(tool, spec, server_name="s") is tool
