"""End-to-end LangGraph wiring for AgentSpec.a2ui (run + stream)."""

from __future__ import annotations

from pathlib import Path

from agentship.runtime import build_agent
from agentship.spec import AgentSpec, load_spec
from agentship_langgraph import models as models_module
from agentship_langgraph.engine import LangGraphEngine
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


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


_SURFACE = {
    "version": "1.0",
    "createSurface": {
        "surfaceId": "checkin-form",
        "components": [
            {"id": "root", "component": "Column", "children": ["title"]},
            {"id": "title", "component": "Text", "text": "Daily Check-In"},
        ],
    },
}


async def test_a2ui_run_emits_surface_out_of_band_and_keeps_text_clean(monkeypatch) -> None:
    call_ui = AIMessage(
        content="",
        tool_calls=[{"name": "emit_a2ui", "args": {"message": _SURFACE}, "id": "call_ui_1"}],
    )
    prose = AIMessage(content="I have opened your daily check-in form.")
    model = _ScriptedModel(script=[call_ui, prose])
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **k: model)

    spec = AgentSpec(name="checkin", engine="langgraph", model="openai/gpt-4o-mini", a2ui=True)
    agent = build_agent(spec)
    assert "emit_a2ui" in agent.compiled.bound_tools

    result = await agent.run("open my check-in")
    assert result.output == "I have opened your daily check-in form."
    assert "createSurface" not in result.output
    assert result.a2ui == [_SURFACE]


async def test_a2ui_stream_yields_a2ui_event_and_clean_content(monkeypatch) -> None:
    call_ui = AIMessage(
        content="",
        tool_calls=[{"name": "emit_a2ui", "args": {"message": _SURFACE}, "id": "call_ui_2"}],
    )
    prose = AIMessage(content="Form ready.")
    model = _ScriptedModel(script=[call_ui, prose])
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **k: model)

    spec = AgentSpec(name="checkin", engine="langgraph", model="openai/gpt-4o-mini", a2ui=True)
    agent = build_agent(spec)

    events = [ev async for ev in agent.stream("open my check-in")]
    a2ui_events = [ev for ev in events if ev.type == "a2ui"]
    content_text = "".join(str(ev.data) for ev in events if ev.type == "content")

    assert len(a2ui_events) == 1
    assert a2ui_events[0].data == _SURFACE
    assert content_text == "Form ready."


def test_a2ui_disabled_does_not_bind_emit_a2ui(monkeypatch) -> None:
    monkeypatch.setattr(
        models_module, "resolve_model", lambda *a, **k: _ScriptedModel(script=[AIMessage("ok")])
    )
    spec = AgentSpec(name="plain", engine="langgraph", model="openai/gpt-4o-mini")
    compiled = LangGraphEngine().build(spec)
    assert "emit_a2ui" not in compiled.bound_tools


async def test_generative_ui_example_runs_offline(monkeypatch) -> None:
    example_path = Path(__file__).resolve().parents[3] / "examples" / "generative-ui.yaml"
    call_ui = AIMessage(
        content="",
        tool_calls=[{"name": "emit_a2ui", "args": {"message": _SURFACE}, "id": "call_ui_ex"}],
    )
    prose = AIMessage(content="Here is your daily check-in form.")
    model = _ScriptedModel(script=[call_ui, prose])
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **k: model)

    spec = load_spec(example_path)
    agent = build_agent(spec)
    result = await agent.run("show my check-in form")

    assert spec.a2ui is True
    assert "emit_a2ui" in agent.compiled.bound_tools
    assert result.output == "Here is your daily check-in form."
    assert result.a2ui == [_SURFACE]
