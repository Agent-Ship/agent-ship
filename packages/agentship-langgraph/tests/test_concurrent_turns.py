"""Two turns on one agent at the same time each keep their own checkpointer.

Under Postgres a turn's saver owns a connection that closes when the turn ends. When the saver
was assigned onto the agent's shared graph, a second turn overwrote the first one's, and the
turn that finished first closed the connection the other was still writing through: the slow
turn died with ``OperationalError: the connection is closed`` after its reply had streamed.
"""

from __future__ import annotations

import asyncio
import time

import pytest
from agentship.runtime import build_agent
from agentship.spec import AgentSpec
from agentship_langgraph.durability import open_checkpointer
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class _SlowWhenAsked(FakeMessagesListChatModel):
    """Replies to the newest human turn; a turn that says "slow" takes a while to answer."""

    def __init__(self) -> None:
        super().__init__(responses=[AIMessage(content="unused")])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        """Runs in an executor thread, so the sleep holds only this turn."""
        said = [m.content for m in messages if m.__class__.__name__ == "HumanMessage"][-1]
        if "slow" in said:
            time.sleep(0.5)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"ok: {said}"))])


@pytest.fixture
def slow_model(monkeypatch):
    import agentship_langgraph.models as models_module

    model = _SlowWhenAsked()
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **k: model)
    return model


def _agent():
    return build_agent(
        AgentSpec(
            name="overlapping", engine="langgraph", model="openai/gpt-4o-mini", prompt="Be brief."
        )
    )


@pytest.mark.asyncio
async def test_binding_a_saver_leaves_the_shared_graph_alone(slow_model) -> None:
    agent = _agent()
    shared = agent.compiled.graph
    before = shared.checkpointer
    async with open_checkpointer(None) as first, open_checkpointer(None) as second:
        a = agent.engine._with_checkpointer(agent.compiled, first)
        b = agent.engine._with_checkpointer(agent.compiled, second)
    assert a is not shared and b is not shared and a is not b
    assert a.checkpointer is first and b.checkpointer is second
    assert shared.checkpointer is before


@pytest.mark.asyncio
async def test_overlapping_streamed_turns_all_finish_under_postgres(
    slow_model, postgres_uri, monkeypatch
) -> None:
    monkeypatch.setenv("AGENT_SESSION_STORE_URI", postgres_uri)
    agent = _agent()

    async def turn(text: str, session: str) -> list:
        return [e async for e in agent.stream(text, session_id=session)]

    texts = [f"{speed} {i}" for i in range(4) for speed in ("slow", "fast")]
    runs = await asyncio.gather(*(turn(text, f"overlap-{text}") for text in texts))
    for text, events in zip(texts, runs, strict=True):
        assert [e for e in events if e.type == "error"] == [], text
        assert events[-1].type == "done", text
        assert any(f"ok: {text}" in str(e.data) for e in events), text
