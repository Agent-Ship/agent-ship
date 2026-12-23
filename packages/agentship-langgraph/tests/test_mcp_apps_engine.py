"""Tests for MCP Apps ``ui://`` resource passthrough in the LangGraph MCP adapter."""

from __future__ import annotations

from pathlib import Path

from agentship.context import Caller, RunContext, current_run
from agentship.mcp_apps import MCP_APP_MIME_TYPE
from agentship.runtime import build_agent
from agentship.spec import McpServerSpec, load_spec
from agentship_langgraph import mcp as mcp_mod
from agentship_langgraph import models as models_module
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from pydantic import Field

_EXAMPLES = Path(__file__).resolve().parents[3] / "examples"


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


class _ScriptedModel(BaseChatModel):
    script: list[AIMessage] = Field(default_factory=list)
    idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        msg = self.script[min(self.idx, len(self.script) - 1)]
        self.idx += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


async def test_generative_ui_mcp_example_fetches_ui_resource_end_to_end(monkeypatch) -> None:
    """The shipped example (yaml + stdio server) emits the ui:// HTML view out-of-band.

    Spawns the real ``examples/mcp/vitals_server.py`` subprocess, drives one turn where the
    model calls ``heart_rate_summary``, and asserts the MCP App resource reaches
    ``Result.mcp_apps`` validated — the full chain a user runs, offline and keyless.
    """
    call_tool = AIMessage(
        content="",
        tool_calls=[{"name": "heart_rate_summary", "args": {}, "id": "call_hr_1"}],
    )
    prose = AIMessage(content="Your resting heart rate is trending down — chart below.")
    monkeypatch.setattr(
        models_module, "resolve_model", lambda *a, **k: _ScriptedModel(script=[call_tool, prose])
    )

    spec = load_spec(_EXAMPLES / "generative-ui-mcp.yaml")
    server = spec.mcp["vitals"]
    assert server.args == ["examples/mcp/vitals_server.py"]
    # Run from the repo root so the example's relative server path resolves, exactly as
    # `agentship serve --agents-dir examples` does.
    server_path = str(_EXAMPLES / "mcp" / "vitals_server.py")
    spec.mcp["vitals"] = server.model_copy(update={"args": [server_path]})
    agent = build_agent(spec)

    result = await agent.run("how is my heart rate?")

    assert result.output == "Your resting heart rate is trending down — chart below."
    assert len(result.mcp_apps) == 1
    app = result.mcp_apps[0]
    assert app["uri"] == "ui://vitals/heart-rate-summary"
    assert app["mimeType"] == MCP_APP_MIME_TYPE
    assert app["server"] == "vitals"
    assert app["tool"] == "heart_rate_summary"
    assert "7-Day Resting Heart Rate" in app["html"]
