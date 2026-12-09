"""PHI-gate and span-tree tests for long-term memory spans (memory.recall / memory.write)."""

from __future__ import annotations

import json
from typing import Any

import agentship_langgraph.models as models_module
import pytest
from agentship.context import Caller
from agentship.memory import InMemoryStore, current_memory
from agentship.observability import RecordingObserver
from agentship.observability.semconv import (
    AS_MEMORY_COUNT,
    AS_MEMORY_LIMIT,
    AS_MEMORY_STORE,
    OI_INPUT_VALUE,
    OI_OUTPUT_VALUE,
    SPAN_MEMORY_RECALL,
    SPAN_MEMORY_WRITE,
)
from agentship.runtime import build_agent
from agentship.spec import AgentSpec, MemorySpec, ObservabilitySpec
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class _SpanTestModel(BaseChatModel):
    model: str = "openai/gpt-4o-mini"

    @property
    def _llm_type(self) -> str:
        return "span-test-memory-model"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        first = str(messages[0].content) if messages else ""
        if "Extract durable" in first:
            last = str(messages[-1].content)
            facts = ["Allergic to penicillin"] if "penicillin" in last.lower() else []
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=json.dumps(facts)))]
            )
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Noted."))])


def _make_agent(
    monkeypatch: pytest.MonkeyPatch, *, capture_content: bool, enabled: bool = True
) -> tuple[Any, RecordingObserver]:
    monkeypatch.setattr(models_module, "resolve_model", lambda *_a, **_kw: _SpanTestModel())
    spec = AgentSpec(
        name="phi-memory-agent",
        engine="langgraph",
        model="openai/gpt-4o-mini",
        prompt="You are a clinical assistant.",
        memory=MemorySpec(enabled=enabled, store="memory", recall_limit=4, extract=True),
        observability=ObservabilitySpec(capture_content=capture_content, exporters=[]),
    )
    observer = RecordingObserver(capture_content=capture_content)
    return build_agent(spec, observer=observer), observer


@pytest.mark.asyncio
async def test_memory_spans_hide_health_content_by_default(monkeypatch: pytest.MonkeyPatch):
    """With capture_content=False (default), memory spans emit counts/store only — never PHI."""
    store = InMemoryStore()
    agent, observer = _make_agent(monkeypatch, capture_content=False)
    caller = Caller(tenant_id="clinic-a", user_id="patient-secret-42")

    tok = current_memory.set(store)
    try:
        await agent.run("I am allergic to penicillin", session_id="s1", caller=caller)
        await agent.run("Check my penicillin allergy", session_id="s2", caller=caller)
    finally:
        current_memory.reset(tok)

    recalls = [
        *observer.trace_view(0).spans(SPAN_MEMORY_RECALL),
        *observer.trace_view(1).spans(SPAN_MEMORY_RECALL),
    ]
    writes = [
        *observer.trace_view(0).spans(SPAN_MEMORY_WRITE),
        *observer.trace_view(1).spans(SPAN_MEMORY_WRITE),
    ]
    assert len(recalls) == 2
    assert len(writes) == 2

    assert recalls[0].attrs[AS_MEMORY_STORE] == "memory"
    assert recalls[0].attrs[AS_MEMORY_LIMIT] == 4
    assert recalls[0].attrs[AS_MEMORY_COUNT] == 0
    assert recalls[1].attrs[AS_MEMORY_COUNT] == 1
    assert writes[0].attrs[AS_MEMORY_STORE] == "memory"
    assert writes[0].attrs[AS_MEMORY_COUNT] == 1

    for span in [*recalls, *writes]:
        assert OI_INPUT_VALUE not in span.attrs
        assert OI_OUTPUT_VALUE not in span.attrs
        blob = json.dumps(dict(span.attrs), default=str).lower()
        assert "penicillin" not in blob
        assert "patient-secret-42" not in blob


@pytest.mark.asyncio
async def test_memory_spans_capture_content_when_opted_in(monkeypatch: pytest.MonkeyPatch):
    """With capture_content=True, memory.recall and memory.write include query and facts."""
    store = InMemoryStore()
    agent, observer = _make_agent(monkeypatch, capture_content=True)
    caller = Caller(tenant_id="clinic-a", user_id="patient-1")

    tok = current_memory.set(store)
    try:
        await agent.run("I am allergic to penicillin", session_id="s1", caller=caller)
        await agent.run("What about penicillin?", session_id="s2", caller=caller)
    finally:
        current_memory.reset(tok)

    writes_0 = list(observer.trace_view(0).spans(SPAN_MEMORY_WRITE))
    recalls_1 = list(observer.trace_view(1).spans(SPAN_MEMORY_RECALL))
    assert "penicillin" in str(writes_0[0].attrs[OI_OUTPUT_VALUE]).lower()
    assert recalls_1[0].attrs[OI_INPUT_VALUE] == "What about penicillin?"
    assert "Allergic to penicillin" in str(recalls_1[0].attrs[OI_OUTPUT_VALUE])


@pytest.mark.asyncio
async def test_memory_spans_not_emitted_when_disabled(monkeypatch: pytest.MonkeyPatch):
    store = InMemoryStore()
    agent, observer = _make_agent(monkeypatch, capture_content=True, enabled=False)
    caller = Caller(tenant_id="clinic-a", user_id="patient-1")

    tok = current_memory.set(store)
    try:
        await agent.run("I am allergic to penicillin", session_id="s1", caller=caller)
    finally:
        current_memory.reset(tok)

    assert list(observer.trace_view(0).spans(SPAN_MEMORY_RECALL)) == []
    assert list(observer.trace_view(0).spans(SPAN_MEMORY_WRITE)) == []
