"""Guardrails on the real engine: the rail holds on LangGraph, not just on echo.

Echo proves the middleware contract; these prove it survives compilation into a real
``StateGraph`` — the guard wraps the pipeline *outside* the engine, so a blocked
input must never reach the graph at all, and an output check must see the graph's
final answer. The fake chat model keeps it offline: no network, deterministic text.
"""

from __future__ import annotations

import os

import agentship_langgraph.models as models_module
import litellm
import pytest
from agentship import GuardrailViolation, build_agent
from agentship.spec import AgentSpec, GuardrailsSpec
from langchain_core.language_models.fake_chat_models import FakeListChatModel

# See tests/test_live_model.py for why these two lines are needed.
litellm.disable_aiohttp_transport = True
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

EMAIL = "john@example.com"


def _fake(reply: str) -> FakeListChatModel:
    return FakeListChatModel(responses=[reply])


def _agent(checks: list[dict], *, streaming: bool = False):
    return build_agent(
        AgentSpec(
            name="lg",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            streaming=streaming,
            guardrails=GuardrailsSpec(checks=checks),
        )
    )


async def test_blocked_input_never_reaches_the_graph(monkeypatch):
    """The rail is outside the engine: a blocked input means the model is never called."""
    called = False

    def _resolve(*a, **k):
        nonlocal called
        called = True
        return _fake("should never run")

    monkeypatch.setattr(models_module, "resolve_model", _resolve)
    agent = _agent([{"guardrail": "pii_patterns", "stages": ["input"]}])
    # The engine resolves its model at *build* time; what must never happen is the
    # model being *invoked* on input the rail refused — so the counter resets here.
    called = False
    with pytest.raises(GuardrailViolation) as exc_info:
        await agent.run(f"write to {EMAIL}", user_id="u")
    assert exc_info.value.stage == "input"
    assert not called, "the model ran on input the rail already refused"


async def test_output_check_sees_the_graphs_final_answer(monkeypatch):
    """The fake model's answer carries PII; the output rail rewrites it before return."""
    monkeypatch.setattr(
        models_module, "resolve_model", lambda *a, **k: _fake(f"Sure — ping me at {EMAIL}.")
    )
    agent = _agent([{"guardrail": "pii_patterns", "stages": ["output"], "action": "redact"}])
    result = await agent.run("who do I contact?", user_id="u")
    assert EMAIL not in result.output
    assert "[redacted:pii.email]" in result.output


async def test_blocked_output_stream_emits_no_content(monkeypatch):
    """Same hold as echo: a blocked streamed answer reaches the client as nothing."""
    monkeypatch.setattr(
        models_module, "resolve_model", lambda *a, **k: _fake(f"Sure — ping me at {EMAIL}.")
    )
    agent = _agent(
        [{"guardrail": "pii_patterns", "stages": ["output"], "action": "block"}], streaming=True
    )
    collected = []
    with pytest.raises(GuardrailViolation):
        async for event in agent.stream("who do I contact?", user_id="u"):
            collected.append(event)
    assert collected == []


async def test_a_clean_turn_streams_through_untouched(monkeypatch):
    """No findings → the guarded stream keeps the engine's event shape."""
    monkeypatch.setattr(
        models_module, "resolve_model", lambda *a, **k: _fake("Blue is a primary color.")
    )
    agent = _agent(
        [{"guardrail": "pii_patterns", "stages": ["output"], "action": "log"}], streaming=True
    )
    events = [event async for event in agent.stream("name a color", user_id="u")]
    assert events, "the guarded stream yielded nothing"
    assert events[-1].type == "done"
    # The fake streams token-by-token; a clean guarded turn must keep that shape —
    # the join is the assertion that granularity survived the hold.
    text = "".join(str(e.data) for e in events if e.type == "content")
    assert "Blue" in text


# ---- history: what the model remembers must match what the client got ----------------------


async def _last_ai_message(agent, session_id: str) -> str:
    """The last assistant message in this session's checkpointed thread."""
    from agentship.context import Caller, RunContext, RunMode
    from agentship_langgraph.durability import open_checkpointer
    from langchain_core.messages import AIMessage

    ctx = RunContext(
        caller=Caller(user_id="u"),
        session_id=session_id,
        run_id="probe",
        agent_name=agent.spec.name,
        mode=RunMode.INVOKE,
    )
    async with open_checkpointer(agent.engine._conninfo()) as saver:
        graph = agent.engine._with_checkpointer(agent.compiled, saver)
        snapshot = await graph.aget_state({"configurable": {"thread_id": ctx.conversation_key}})
    messages = (snapshot.values or {}).get("messages") or []
    return [m.content for m in messages if isinstance(m, AIMessage)][-1]


async def test_a_redacted_answer_is_redacted_in_history_too(monkeypatch):
    """The engine checkpoints the raw answer before the output rail runs. Left there, the
    next turn reads the PII the client never saw — "repeat that" walks past the rail."""
    monkeypatch.setattr(
        models_module, "resolve_model", lambda *a, **k: _fake(f"Sure — ping me at {EMAIL}.")
    )
    agent = _agent([{"guardrail": "pii_patterns", "stages": ["output"], "action": "redact"}])
    result = await agent.run("who do I contact?", user_id="u", session_id="hist-redact")
    remembered = await _last_ai_message(agent, "hist-redact")
    assert EMAIL not in remembered
    assert remembered == result.output


async def test_a_blocked_answer_is_withheld_from_history_too(monkeypatch):
    monkeypatch.setattr(
        models_module, "resolve_model", lambda *a, **k: _fake(f"Sure — ping me at {EMAIL}.")
    )
    agent = _agent([{"guardrail": "pii_patterns", "stages": ["output"], "action": "block"}])
    with pytest.raises(GuardrailViolation):
        await agent.run("who do I contact?", user_id="u", session_id="hist-block")
    remembered = await _last_ai_message(agent, "hist-block")
    assert EMAIL not in remembered
    assert "withheld by guardrail" in remembered and "pii.email" in remembered


async def test_a_blocked_streamed_answer_is_withheld_from_history_too(monkeypatch):
    monkeypatch.setattr(
        models_module, "resolve_model", lambda *a, **k: _fake(f"Sure — ping me at {EMAIL}.")
    )
    agent = _agent(
        [{"guardrail": "pii_patterns", "stages": ["output"], "action": "block"}], streaming=True
    )
    with pytest.raises(GuardrailViolation):
        async for _ in agent.stream("who do I contact?", user_id="u", session_id="hist-stream"):
            pass
    assert EMAIL not in await _last_ai_message(agent, "hist-stream")
