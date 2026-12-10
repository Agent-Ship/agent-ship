"""Within-session short-term memory strategies: window, tokens, and summarize."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from agentship.errors import SpecError

from .contracts import ChatMessage, ShortTermMemory, Summarizer

if TYPE_CHECKING:
    from agentship.spec import ShortTermMemorySpec

TokenCounter = Callable[[ChatMessage], int]


def estimate_tokens(message: ChatMessage) -> int:
    """Lightweight deterministic token estimator (~4 chars/token plus framing)."""
    return max(1, len(message.content) // 4 + 4)


def _split_system(messages: Sequence[ChatMessage]) -> tuple[list[ChatMessage], list[ChatMessage]]:
    """Keep leading system messages pinned while trimming conversational turns."""
    system: list[ChatMessage] = []
    rest: list[ChatMessage] = []
    leading = True
    for msg in messages:
        if leading and msg.role == "system":
            system.append(msg)
        else:
            leading = False
            rest.append(msg)
    return system, rest


class WindowMemory:
    """Keeps leading system messages plus the last ``max_turns`` user/assistant exchanges."""

    def __init__(self, max_turns: int = 20) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self.max_turns = max_turns

    async def select(self, messages: Sequence[ChatMessage]) -> list[ChatMessage]:
        system, rest = _split_system(messages)
        if not rest:
            return system
        user_indices = [i for i, m in enumerate(rest) if m.role == "user"]
        if len(user_indices) <= self.max_turns:
            return [*system, *rest]
        cutoff = user_indices[-self.max_turns]
        return [*system, *rest[cutoff:]]


class TokenBudgetMemory:
    """Keeps leading system messages plus the newest turns fitting ``max_tokens``."""

    def __init__(self, max_tokens: int = 8000, *, counter: TokenCounter = estimate_tokens) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        self.max_tokens = max_tokens
        self._count = counter

    async def select(self, messages: Sequence[ChatMessage]) -> list[ChatMessage]:
        system, rest = _split_system(messages)
        budget = self.max_tokens - sum(self._count(m) for m in system)
        kept: list[ChatMessage] = []
        used = 0
        for msg in reversed(rest):
            cost = self._count(msg)
            if kept and used + cost > budget:
                break
            kept.append(msg)
            used += cost
        kept.reverse()
        return [*system, *kept]


class SummarizingMemory:
    """Summarizes older turns via ``summarizer`` when total tokens exceed ``max_tokens``."""

    def __init__(
        self,
        max_tokens: int = 8000,
        *,
        keep_recent: int = 4,
        summarizer: Summarizer,
        counter: TokenCounter = estimate_tokens,
    ) -> None:
        if max_tokens < 1 or keep_recent < 1:
            raise ValueError("max_tokens and keep_recent must be >= 1")
        self.max_tokens = max_tokens
        self.keep_recent = keep_recent
        self._summarizer = summarizer
        self._count = counter

    async def select(self, messages: Sequence[ChatMessage]) -> list[ChatMessage]:
        system, rest = _split_system(messages)
        total = sum(self._count(m) for m in messages)
        if total <= self.max_tokens or len(rest) <= self.keep_recent:
            return [*system, *rest]
        older = rest[: -self.keep_recent]
        recent = rest[-self.keep_recent :]
        summary = (await self._summarizer.summarize(older)).strip()
        if not summary:
            return [*system, *recent]
        recap = ChatMessage(role="system", content=f"Summary of earlier conversation:\n{summary}")
        return [*system, recap, *recent]


def build_short_term_memory(
    spec: ShortTermMemorySpec, *, summarizer: Summarizer | None = None
) -> ShortTermMemory:
    """Build the configured :class:`ShortTermMemory` strategy from ``spec``."""
    if spec.strategy == "window":
        return WindowMemory(max_turns=spec.max_turns)
    if spec.strategy == "tokens":
        return TokenBudgetMemory(max_tokens=spec.max_tokens)
    if spec.strategy == "summarize":
        if summarizer is None:
            raise SpecError("short_term strategy 'summarize' requires a summarizer")
        return SummarizingMemory(
            max_tokens=spec.max_tokens, keep_recent=spec.keep_recent, summarizer=summarizer
        )
    raise SpecError(f"unknown short_term memory strategy: {spec.strategy!r}")
