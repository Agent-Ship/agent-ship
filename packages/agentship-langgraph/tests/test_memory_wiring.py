"""End-to-end wiring tests for short-term memory in LangGraphEngine."""

from __future__ import annotations

from agentship.context import Caller
from agentship.runtime import build_agent
from agentship.spec import AgentSpec, MemorySpec, ShortTermMemorySpec
from agentship_langgraph import models as models_module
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
