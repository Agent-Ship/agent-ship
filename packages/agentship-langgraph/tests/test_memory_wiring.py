"""End-to-end wiring tests for short-term and long-term memory in LangGraphEngine."""

from __future__ import annotations

import pytest
from agentship.context import Caller
from agentship.errors import CapabilityError
from agentship.memory import current_memory
from agentship.runtime import build_agent
from agentship.spec import AgentSpec, LongTermMemorySpec, MemorySpec, ShortTermMemorySpec
from agentship_langgraph import models as models_module
from agentship_memory import InMemoryStore, MemoryCapabilities, MemoryScope
from langchain_core.messages import AIMessage, BaseMessage


class _RecordingFakeModel:
    """Offline chat model that records messages received on each call."""

    def __init__(self, reply: str = "Noted.", extract_json: str = "[]") -> None:
        self._reply = reply
        self._extract_json = extract_json
        self.seen: list[list[BaseMessage]] = []
        self.extract_calls = 0

    def _respond(self, messages: list[BaseMessage]) -> AIMessage:
        self.seen.append(list(messages))
        first = str(messages[0].content) if messages else ""
        if "Return ONLY a JSON array" in first:
            self.extract_calls += 1
            return AIMessage(content=self._extract_json)
        if "Summarize the earlier conversation" in first:
            return AIMessage(content="Earlier summary.")
        return AIMessage(content=self._reply)

    def invoke(self, messages: list[BaseMessage], config=None) -> AIMessage:
        return self._respond(messages)

    async def ainvoke(self, messages: list[BaseMessage], config=None) -> AIMessage:
        return self._respond(messages)


async def test_cross_session_recall_and_extraction(monkeypatch):
    fake = _RecordingFakeModel(reply="I will note that.", extract_json='["Allergic to penicillin"]')
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: fake)

    store = InMemoryStore()
    token = current_memory.set(store)
    try:
        spec = AgentSpec(
            name="care-assistant",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            prompt="You are a care assistant.",
            memory=MemorySpec(long_term=LongTermMemorySpec(store="memory")),
        )
        agent = build_agent(spec)

        r1 = await agent.run(
            "I am allergic to penicillin.",
            caller=Caller(tenant_id="clinic-a", user_id="u1", session_id="s1"),
        )
        assert r1.output == "I will note that."
        stored = await store.list(MemoryScope(tenant_id="clinic-a", user_id="u1"))
        assert [rec.content for rec in stored] == ["Allergic to penicillin"]

        fake.seen.clear()
        await agent.run(
            "What antibiotics should I avoid?",
            caller=Caller(tenant_id="clinic-a", user_id="u1", session_id="s2"),
        )
        assert any("Allergic to penicillin" in str(m.content) for m in fake.seen[0])

        # Another user in the same tenant never sees u1's memories.
        fake.seen.clear()
        await agent.run(
            "What antibiotics should I avoid?",
            caller=Caller(tenant_id="clinic-a", user_id="u2", session_id="s3"),
        )
        assert not any("Allergic to penicillin" in str(m.content) for m in fake.seen[0])
    finally:
        current_memory.reset(token)


async def test_short_term_window_trims_model_context_and_keeps_full_checkpoint(monkeypatch):
    from agentship_langgraph.durability import _MEMORY_SAVER

    fake = _RecordingFakeModel(reply="ok")
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: fake)

    spec = AgentSpec(
        name="windowed",
        engine="langgraph",
        model="openai/gpt-4o-mini",
        prompt="Be concise.",
        durability="checkpoint",
        memory=MemorySpec(short_term=ShortTermMemorySpec(strategy="window", max_turns=2)),
    )
    agent = build_agent(spec)
    caller = Caller(tenant_id="t1", user_id="u1")

    for i in range(5):
        await agent.run(f"Turn {i} message", caller=caller, session_id="s-win-e2e")

    last_prompt = [str(m.content) for m in fake.seen[-1]]
    assert "Be concise." in last_prompt
    assert "Turn 3 message" in last_prompt and "Turn 4 message" in last_prompt
    assert "Turn 0 message" not in last_prompt and "Turn 1 message" not in last_prompt

    ckpt = _MEMORY_SAVER.get_tuple({"configurable": {"thread_id": "t1/windowed/s-win-e2e"}})
    assert ckpt is not None
    saved = [str(m.content) for m in ckpt.checkpoint["channel_values"]["messages"]]
    assert len(saved) == 11  # 1 system + 5 user + 5 assistant
    assert "Turn 0 message" in saved and "Turn 4 message" in saved


async def test_short_term_tokens_trims_model_context_and_keeps_full_checkpoint(monkeypatch):
    from agentship_langgraph.durability import _MEMORY_SAVER

    fake = _RecordingFakeModel(reply="Ack " + ("r" * 40))
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: fake)

    spec = AgentSpec(
        name="budgeted",
        engine="langgraph",
        model="openai/gpt-4o-mini",
        prompt="Be concise.",
        durability="checkpoint",
        memory=MemorySpec(short_term=ShortTermMemorySpec(strategy="tokens", max_tokens=45)),
    )
    agent = build_agent(spec)
    caller = Caller(tenant_id="t1", user_id="u1")

    for i in range(5):
        await agent.run(f"Budget turn {i} " + ("x" * 40), caller=caller, session_id="s-tok-e2e")

    last_prompt = [str(m.content) for m in fake.seen[-1]]
    assert last_prompt[0] == "Be concise."
    assert any("Budget turn 4" in c for c in last_prompt)
    assert not any("Budget turn 0" in c for c in last_prompt)
    assert len(last_prompt) < 11

    ckpt = _MEMORY_SAVER.get_tuple({"configurable": {"thread_id": "t1/budgeted/s-tok-e2e"}})
    assert ckpt is not None
    assert len(ckpt.checkpoint["channel_values"]["messages"]) == 11


async def test_short_term_summarize_compacts_model_context_and_keeps_full_checkpoint(monkeypatch):
    from agentship_langgraph.durability import _MEMORY_SAVER

    fake = _RecordingFakeModel(reply="Noted " + ("r" * 40))
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: fake)

    spec = AgentSpec(
        name="summarized",
        engine="langgraph",
        model="openai/gpt-4o-mini",
        prompt="Be concise.",
        durability="checkpoint",
        memory=MemorySpec(
            short_term=ShortTermMemorySpec(strategy="summarize", max_tokens=40, keep_recent=2)
        ),
    )
    agent = build_agent(spec)
    caller = Caller(tenant_id="t1", user_id="u1")

    for i in range(5):
        await agent.run(f"Long turn {i} " + ("x" * 40), caller=caller, session_id="s-sum-e2e")

    # Filter out summarizer calls to inspect the final chat turn's prompt.
    chat_prompts = [
        [str(m.content) for m in call]
        for call in fake.seen
        if not str(call[0].content).startswith("Summarize the earlier conversation")
    ]
    last_prompt = chat_prompts[-1]
    assert last_prompt[0] == "Be concise."
    assert any("Summary of earlier conversation:" in c for c in last_prompt)
    assert any("Long turn 4" in c for c in last_prompt)
    assert not any("Long turn 0" in c for c in last_prompt)

    ckpt = _MEMORY_SAVER.get_tuple({"configurable": {"thread_id": "t1/summarized/s-sum-e2e"}})
    assert ckpt is not None
    saved = [str(m.content) for m in ckpt.checkpoint["channel_values"]["messages"]]
    assert len(saved) == 11
    assert any("Long turn 0" in c for c in saved) and any("Long turn 4" in c for c in saved)

    # Streaming a turn that triggers summarization must not emit summary tokens to the caller.
    streamed = [
        ev.data
        async for ev in agent.stream(
            "Long turn 5 " + ("x" * 40), caller=caller, session_id="s-sum-e2e"
        )
        if ev.type == "content"
    ]
    assert "".join(str(c) for c in streamed).startswith("Noted ")


async def test_store_with_built_in_extraction_skips_agentship_extractor(monkeypatch):
    class _BuiltInStore(InMemoryStore):
        capabilities = MemoryCapabilities(
            vector_search=True, built_in_extraction=True, bitemporal=False, history=True
        )

    fake = _RecordingFakeModel(reply="Got it.", extract_json='["Should not be called"]')
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: fake)

    store = _BuiltInStore()
    token = current_memory.set(store)
    try:
        spec = AgentSpec(
            name="mem0-like",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            memory=MemorySpec(long_term=LongTermMemorySpec(store="memory")),
        )
        agent = build_agent(spec)
        await agent.run(
            "Remember I prefer morning appointments.",
            caller=Caller(tenant_id="t1", user_id="u1", session_id="s1"),
        )
        assert fake.extract_calls == 0
        stored = await store.list(MemoryScope(tenant_id="t1", user_id="u1"))
        assert len(stored) == 1
        assert "morning appointments" in stored[0].content
    finally:
        current_memory.reset(token)


def test_build_fails_when_store_lacks_requested_capability(monkeypatch):
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: _RecordingFakeModel())
    spec = AgentSpec(
        name="strict-mem",
        engine="langgraph",
        model="openai/gpt-4o-mini",
        memory=MemorySpec(long_term=LongTermMemorySpec(store="mem0", require_bitemporal=True)),
    )
    with pytest.raises(CapabilityError, match="bitemporal"):
        build_agent(spec)


async def test_recall_failure_does_not_break_turn(monkeypatch):
    class _BrokenStore(InMemoryStore):
        async def search(self, *args, **kwargs):
            raise RuntimeError("db offline")

    fake = _RecordingFakeModel(reply="Still working.")
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: fake)
    token = current_memory.set(_BrokenStore())
    try:
        spec = AgentSpec(
            name="resilient",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            memory=MemorySpec(long_term=LongTermMemorySpec(store="memory", extract=False)),
        )
        agent = build_agent(spec)
        res = await agent.run("Hello", caller=Caller(tenant_id="t1", user_id="u1"))
        assert res.output == "Still working."
    finally:
        current_memory.reset(token)


async def test_write_failure_does_not_break_turn(monkeypatch):
    class _BrokenWriteStore(InMemoryStore):
        async def add(self, *args, **kwargs):
            raise RuntimeError("disk full")

    fake = _RecordingFakeModel(reply="Turn completed.", extract_json='["Some fact"]')
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: fake)
    token = current_memory.set(_BrokenWriteStore())
    try:
        spec = AgentSpec(
            name="write-resilient",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            memory=MemorySpec(long_term=LongTermMemorySpec(store="memory")),
        )
        agent = build_agent(spec)
        res = await agent.run(
            "I am allergic to penicillin.", caller=Caller(tenant_id="t1", user_id="u1")
        )
        assert res.output == "Turn completed."
    finally:
        current_memory.reset(token)


async def test_cross_tenant_isolation_through_engine(monkeypatch):
    fake = _RecordingFakeModel(reply="ok", extract_json='["Allergic to penicillin"]')
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: fake)

    store = InMemoryStore()
    token = current_memory.set(store)
    try:
        spec = AgentSpec(
            name="tenant-care",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            memory=MemorySpec(long_term=LongTermMemorySpec(store="memory")),
        )
        agent = build_agent(spec)
        await agent.run(
            "I am allergic to penicillin.",
            caller=Caller(tenant_id="clinic-a", user_id="alice", session_id="s1"),
        )

        # Same user id in a different tenant never sees clinic-a's memories.
        fake.seen.clear()
        await agent.run(
            "What antibiotics should I avoid?",
            caller=Caller(tenant_id="clinic-b", user_id="alice", session_id="s2"),
        )
        assert not any("Allergic to penicillin" in str(m.content) for m in fake.seen[0])
    finally:
        current_memory.reset(token)


async def test_recall_limit_caps_memories_sent_to_model(monkeypatch):
    fake = _RecordingFakeModel(reply="ok")
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: fake)

    store = InMemoryStore()
    scope = MemoryScope(tenant_id="t1", user_id="u1")
    for i in range(6):
        await store.add(scope, f"fact number {i} about the user")
    token = current_memory.set(store)
    try:
        spec = AgentSpec(
            name="limited",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            memory=MemorySpec(
                long_term=LongTermMemorySpec(store="memory", recall_limit=2, extract=False)
            ),
        )
        agent = build_agent(spec)
        await agent.run("What do you know about me?", caller=Caller(tenant_id="t1", user_id="u1"))
        prompt_text = "\n".join(str(m.content) for m in fake.seen[0])
        recalled = sum(1 for i in range(6) if f"fact number {i}" in prompt_text)
        assert recalled <= 2
    finally:
        current_memory.reset(token)


async def test_extract_false_writes_nothing(monkeypatch):
    fake = _RecordingFakeModel(reply="ok", extract_json='["Allergic to penicillin"]')
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: fake)

    store = InMemoryStore()
    token = current_memory.set(store)
    try:
        spec = AgentSpec(
            name="no-extract",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            memory=MemorySpec(long_term=LongTermMemorySpec(store="memory", extract=False)),
        )
        agent = build_agent(spec)
        await agent.run("I am allergic to penicillin.", caller=Caller(tenant_id="t1", user_id="u1"))
        assert fake.extract_calls == 0
        assert await store.list(MemoryScope(tenant_id="t1", user_id="u1")) == []
    finally:
        current_memory.reset(token)
