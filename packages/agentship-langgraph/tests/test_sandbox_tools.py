"""ADR 0009 — the LangGraph engine binds a ``sandbox:`` block's tools and runs code out of process.

Offline: a scripted model asks for ``run_python``; the real ``single`` ReAct loop executes it in the
agent's sandbox (the ``subprocess`` backend, so no Docker is needed) and the model reads the
output back. The team test pins the isolation boundary in a multi-agent system: the members that
run code each get their own sandbox, and the supervisor that routes to them gets none.
"""

from __future__ import annotations

import os

import agentship_langgraph.models as models_module
import pytest
from agentship.context import Caller, RunContext, RunMode
from agentship.errors import CapabilityError
from agentship.runtime import build_agent
from agentship.spec import AgentSpec, SandboxSpec
from agentship_langgraph.engine import LangGraphEngine
from langchain_core.messages import AIMessage
from test_tool_execution import ScriptedModel

LOCAL = SandboxSpec(backend="subprocess", isolation="process", tools=["run_python", "run_shell"])


def _ctx(thread: str) -> RunContext:
    return RunContext(
        caller=Caller(user_id="u"),
        session_id=thread,
        run_id="r",
        agent_name="coder",
        mode=RunMode.INVOKE,
    )


async def test_model_written_code_runs_in_the_sandbox_not_the_agent(monkeypatch):
    code = "import os; print('pid', os.getpid()); print(sum(range(10)))"
    asks = AIMessage(
        content="", tool_calls=[{"name": "run_python", "args": {"code": code}, "id": "c1"}]
    )
    model = ScriptedModel(script=[asks, AIMessage(content="45")])
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **k: model)

    spec = AgentSpec(name="coder", engine="langgraph", model="x", sandbox=LOCAL)
    engine = LangGraphEngine()
    compiled = engine.build(spec)
    assert {"run_python", "run_shell"} <= set(compiled.bound_tools)

    result = await engine.run(compiled, "sum 0..9 with code", _ctx("sbx-thread"))

    assert result.output == "45"
    tool_messages = [m for m in model.seen[1] if m.type == "tool"]
    text = str(tool_messages[-1].content)
    assert "exit code 0" in text and "45" in text
    sandbox_pid = int(text.split("pid ")[1].split()[0])
    assert sandbox_pid != os.getpid(), "the code ran inside the agent's own process"


def test_a_weaker_backend_than_the_spec_demands_fails_the_build():
    spec = AgentSpec(
        name="coder",
        engine="langgraph",
        model="x",
        sandbox=SandboxSpec(backend="subprocess", isolation="gvisor"),
    )
    with pytest.raises(CapabilityError, match="requires sandbox isolation 'gvisor'"):
        LangGraphEngine().build(spec)


def test_each_team_member_gets_its_own_sandbox_and_the_supervisor_none(tmp_path, monkeypatch):
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **k: ScriptedModel())
    sandbox = "sandbox: {backend: subprocess, isolation: process}\n"
    (tmp_path / "analyst.yaml").write_text(
        f"name: analyst\nengine: langgraph\nmodel: x\nprompt: analyse\n{sandbox}"
    )
    (tmp_path / "writer.yaml").write_text(
        "name: writer\nengine: langgraph\nmodel: x\nprompt: write\n"
    )
    (tmp_path / "team.yaml").write_text(
        "name: team\nengine: langgraph\nmodel: x\nmembers:\n"
        "  - {name: analyst, ref: analyst.yaml, description: runs numbers}\n"
        "  - {name: writer, ref: writer.yaml, description: writes prose}\n"
    )

    team = build_agent(str(tmp_path / "team.yaml"))
    analyst = build_agent(str(tmp_path / "analyst.yaml"))
    writer = build_agent(str(tmp_path / "writer.yaml"))

    assert not team.compiled.bound_tools
    assert "run_python" in analyst.compiled.bound_tools
    assert not writer.compiled.bound_tools
