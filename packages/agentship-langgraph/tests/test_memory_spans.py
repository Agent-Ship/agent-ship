"""Tests for PHI-gated ``memory.recall`` and ``memory.write`` observability spans."""

from __future__ import annotations

from agentship.context import Caller
from agentship.memory import current_memory
from agentship.observability import RecordingObserver
from agentship.observability.semconv import (
    AS_MEMORY_COUNT,
    AS_MEMORY_STORE,
    OI_INPUT_VALUE,
    OI_OUTPUT_VALUE,
    SPAN_MEMORY_RECALL,
    SPAN_MEMORY_WRITE,
)
from agentship.runtime import build_agent
from agentship.spec import AgentSpec, LongTermMemorySpec, MemorySpec
from agentship_langgraph import models as models_module
from agentship_memory import InMemoryStore, MemoryRecord, MemoryScope
from langchain_core.messages import AIMessage, BaseMessage


class _FakeModel:
    def _reply(self, messages: list[BaseMessage]) -> AIMessage:
        first = str(messages[0].content) if messages else ""
        if "Return ONLY a JSON array" in first:
            return AIMessage(content='["Takes metformin 500mg daily"]')
        return AIMessage(content="Noted.")

    def invoke(self, messages: list[BaseMessage], config=None) -> AIMessage:
        return self._reply(messages)

    async def ainvoke(self, messages: list[BaseMessage], config=None) -> AIMessage:
        return self._reply(messages)


async def _run_with_observer(monkeypatch, *, capture_content: bool):
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **kw: _FakeModel())
    store = InMemoryStore()
    await store.add(
        MemoryScope(tenant_id="clinic-1", user_id="p-1"),
        MemoryRecord(content="Allergic to penicillin"),
    )
    observer = RecordingObserver(capture_content=capture_content)
    token = current_memory.set(store)
    try:
        spec = AgentSpec(
            name="phi-check",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            memory=MemorySpec(long_term=LongTermMemorySpec(store="memory")),
        )
        agent = build_agent(spec, observer=observer)
        await agent.run(
            "I also take metformin for penicillin-safe care.",
            caller=Caller(tenant_id="clinic-1", user_id="p-1", session_id="s-1"),
        )
    finally:
        current_memory.reset(token)
    trace = observer.trace_view(0)
    return list(trace.spans(SPAN_MEMORY_RECALL)), list(trace.spans(SPAN_MEMORY_WRITE))


async def test_memory_spans_redact_phi_by_default(monkeypatch):
    recalls, writes = await _run_with_observer(monkeypatch, capture_content=False)
    assert len(recalls) == 1 and len(writes) == 1
    assert recalls[0].attrs[AS_MEMORY_STORE] == "memory"
    assert recalls[0].attrs[AS_MEMORY_COUNT] == 1
    assert OI_INPUT_VALUE not in recalls[0].attrs
    assert OI_OUTPUT_VALUE not in recalls[0].attrs
    assert OI_OUTPUT_VALUE not in writes[0].attrs
    assert "penicillin" not in str(recalls[0].attrs)
    assert "metformin" not in str(writes[0].attrs)


async def test_memory_spans_include_content_when_capture_content_true(monkeypatch):
    recalls, writes = await _run_with_observer(monkeypatch, capture_content=True)
    assert "penicillin" in recalls[0].attrs[OI_INPUT_VALUE]
    assert "Allergic to penicillin" in recalls[0].attrs[OI_OUTPUT_VALUE]
    assert "metformin" in writes[0].attrs[OI_OUTPUT_VALUE]
