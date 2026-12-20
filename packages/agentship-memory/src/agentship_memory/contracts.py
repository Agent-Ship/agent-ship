"""Short-term memory contracts shared by the built-in strategies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ChatMessage:
    """Minimal role/content message passed through :class:`ShortTermMemory`."""

    role: str
    content: str


class ShortTermMemory(Protocol):
    """Selects which thread messages are sent to the model on each turn."""

    async def select(self, messages: Sequence[ChatMessage]) -> list[ChatMessage]:
        """Return the subset/condensed form of ``messages`` for the model context."""
        ...


class Summarizer(Protocol):
    """Summarizes older turns into a concise recap for :class:`SummarizingMemory`."""

    async def summarize(self, messages: Sequence[ChatMessage]) -> str:
        """Produce a concise recap of ``messages``."""
        ...
