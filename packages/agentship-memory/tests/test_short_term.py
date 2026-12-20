"""Tests for short-term memory strategies (window, tokens, summarize)."""

from __future__ import annotations

import pytest
from agentship.errors import SpecError
from agentship.spec import ShortTermMemorySpec
from agentship_memory import (
    ChatMessage,
    SummarizingMemory,
    TokenBudgetMemory,
    WindowMemory,
    build_short_term_memory,
)


class _StubSummarizer:
    def __init__(self) -> None:
        self.calls: list[list[ChatMessage]] = []

    async def summarize(self, messages) -> str:
        batch = list(messages)
        self.calls.append(batch)
        return f"Summarized {len(batch)} earlier messages."


def _conversation(turns: int) -> list[ChatMessage]:
    msgs = [ChatMessage(role="system", content="You are helpful.")]
    for i in range(turns):
        msgs.append(ChatMessage(role="user", content=f"Question {i} " + ("x" * 40)))
        msgs.append(ChatMessage(role="assistant", content=f"Answer {i} " + ("y" * 40)))
    return msgs


async def test_window_memory_keeps_system_and_last_n_turns():
    mem = WindowMemory(max_turns=2)
    selected = await mem.select(_conversation(5))
    assert selected[0].role == "system"
    users = [m.content for m in selected if m.role == "user"]
    assert len(users) == 2
    assert users[0].startswith("Question 3")
    assert users[1].startswith("Question 4")


async def test_token_budget_memory_keeps_system_and_newest_fitting_messages():
    mem = TokenBudgetMemory(max_tokens=45)
    selected = await mem.select(_conversation(5))
    assert selected[0].role == "system"
    assert len(selected) < 11
    assert selected[-1].content.startswith("Answer 4")


async def test_summarizing_memory_compacts_older_turns_when_over_budget():
    summarizer = _StubSummarizer()
    mem = SummarizingMemory(max_tokens=40, keep_recent=2, summarizer=summarizer)
    selected = await mem.select(_conversation(4))
    assert len(summarizer.calls) == 1
    assert selected[0].role == "system"
    assert "Summary of earlier conversation:" in selected[1].content
    assert selected[-2].content.startswith("Question 3")
    assert selected[-1].content.startswith("Answer 3")


async def test_build_short_term_memory_dispatches_and_validates():
    assert isinstance(build_short_term_memory(ShortTermMemorySpec(strategy="window")), WindowMemory)
    assert isinstance(
        build_short_term_memory(ShortTermMemorySpec(strategy="tokens", max_tokens=500)),
        TokenBudgetMemory,
    )
    summarizer = _StubSummarizer()
    assert isinstance(
        build_short_term_memory(
            ShortTermMemorySpec(strategy="summarize", max_tokens=500), summarizer=summarizer
        ),
        SummarizingMemory,
    )
    with pytest.raises(SpecError, match="summarizer"):
        build_short_term_memory(ShortTermMemorySpec(strategy="summarize"))
