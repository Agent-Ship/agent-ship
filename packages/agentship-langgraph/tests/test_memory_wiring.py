"""End-to-end LangGraph tests for cross-session long-term memory wiring (#114).

Uses a fake ``BaseChatModel`` subclass (never faking AgentShip code) to prove:
- a fact stated in session 1 is extracted and recalled in session 2 for the same user,
- another user or another tenant never recalls it,
- streaming turns recall and extract identically to ``run``,
- memory faults fail open and never break a user turn.
"""

from __future__ import annotations

import json

import agentship_langgraph.models as models_module
import pytest
from agentship.context import Caller
from agentship.memory import InMemoryStore, MemoryRecord, current_memory
from agentship.runtime import build_agent
from agentship.spec import AgentSpec, MemorySpec
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class _MemoryFakeModel(BaseChatModel):
    """Fake chat model that handles both normal replies and JSON fact extraction."""

    model: str = "openai/gpt-4o-mini"
    seen_turns: list[list[str]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "memory-fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        first = str(messages[0].content) if messages else ""
        if first.startswith("Extract durable, user-specific facts"):
            body = str(messages[-1].content)
            facts = []
            for line in body.splitlines():
                if line.startswith("User: "):
                    utterance = line.removeprefix("User: ").strip()
                    if any(k in utterance.lower() for k in ("allergic", "prefer", "take ")):
                        facts.append(utterance)
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=json.dumps(facts)))]
            )

        texts = [f"{m.type}:{m.content}" for m in messages]
        self.seen_turns.append(texts)
        recalled = [
            str(m.content) for m in messages if m.type == "system" and "Long-term" in str(m.content)
        ]
        reply = f"recalled={recalled[0]}" if recalled else "no-memory"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


@pytest.fixture
def memory_store():
    store = InMemoryStore()
    token = current_memory.set(store)
    try:
        yield store
    finally:
        current_memory.reset(token)


async def test_fact_recalled_in_new_session_and_isolated_by_user_and_tenant(
    monkeypatch, memory_store
):
    fake = _MemoryFakeModel()
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: fake)

    agent = build_agent(
        AgentSpec(
            name="health-coach",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            prompt="You are a health assistant.",
            memory=MemorySpec(store="memory", recall_limit=5, extract=True),
        )
    )

    alice_a = Caller(tenant_id="tenant-a", user_id="alice")
    bob_a = Caller(tenant_id="tenant-a", user_id="bob")
    alice_b = Caller(tenant_id="tenant-b", user_id="alice")

    # Session 1: Alice states a fact; extraction persists it under ("tenant-a", "alice").
    r1 = await agent.run("I am allergic to penicillin.", caller=alice_a, session_id="sess-1")
    assert r1.output == "no-memory"

    # Session 2 (brand new session_id!): Alice recalls the fact from session 1.
    r2 = await agent.run("What antibiotics should I avoid?", caller=alice_a, session_id="sess-2")
    assert "I am allergic to penicillin." in r2.output

    # Same tenant, different user (Bob) -> never recalls Alice's fact.
    r_bob = await agent.run("What antibiotics should I avoid?", caller=bob_a, session_id="sess-3")
    assert r_bob.output == "no-memory"

    # Different tenant, same user_id (Alice in tenant-b) -> never recalls tenant-a's fact.
    r_other_tenant = await agent.run(
        "What antibiotics should I avoid?", caller=alice_b, session_id="sess-4"
    )
    assert r_other_tenant.output == "no-memory"


async def test_stream_recalls_and_extracts_across_sessions(monkeypatch, memory_store):
    fake = _MemoryFakeModel()
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: fake)

    agent = build_agent(
        AgentSpec(
            name="coach-stream",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            streaming=True,
            memory=MemorySpec(store="memory"),
        )
    )
    alice = Caller(tenant_id="acme", user_id="alice")

    events_1 = [
        e async for e in agent.stream("I prefer morning check-ins.", caller=alice, session_id="s1")
    ]
    assert any(e.type == "done" for e in events_1)

    events_2 = [
        e async for e in agent.stream("When should we check in?", caller=alice, session_id="s2")
    ]
    answer_2 = "".join(str(e.data) for e in events_2 if e.type == "content")
    assert "I prefer morning check-ins." in answer_2


async def test_memory_disabled_or_extract_false(monkeypatch, memory_store):
    fake = _MemoryFakeModel()
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: fake)
    alice = Caller(tenant_id="acme", user_id="alice")
    await memory_store.store(("acme", "alice"), MemoryRecord(content="Takes vitamin D"))

    disabled = build_agent(
        AgentSpec(
            name="no-mem",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            memory=MemorySpec(enabled=False),
        )
    )
    assert (await disabled.run("vitamin D?", caller=alice, session_id="d1")).output == "no-memory"

    read_only = build_agent(
        AgentSpec(
            name="ro-mem",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            memory=MemorySpec(extract=False),
        )
    )
    res = await read_only.run("I am allergic to sulfa.", caller=alice, session_id="r1")
    assert "Takes vitamin D" in res.output
    assert len(await memory_store.recall(("acme", "alice"), "sulfa")) == 1


async def test_failing_memory_store_fails_open(monkeypatch):
    class _BrokenStore:
        async def store(self, scope, record):
            raise RuntimeError("db down")

        async def recall(self, scope, query, **kwargs):
            raise RuntimeError("db down")

        async def forget(self, scope, *, record_id=None):
            raise RuntimeError("db down")

    fake = _MemoryFakeModel()
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: fake)
    agent = build_agent(
        AgentSpec(
            name="resilient",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            memory=MemorySpec(store="memory"),
        )
    )
    token = current_memory.set(_BrokenStore())
    try:
        res = await agent.run(
            "I am allergic to latex.", caller=Caller(user_id="alice"), session_id="f1"
        )
        assert res.output == "no-memory"
    finally:
        current_memory.reset(token)
