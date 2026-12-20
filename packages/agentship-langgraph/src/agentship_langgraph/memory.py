"""Short-term memory integration for the LangGraph engine: strategy construction,
message selection, and the model-backed summarizer for ``strategy: summarize``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from agentship_memory import ChatMessage, ShortTermMemory, build_short_term_memory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

if TYPE_CHECKING:
    from agentship.spec import MemorySpec
    from langchain_core.language_models.chat_models import BaseChatModel

_SUMMARIZE_SYSTEM = (
    "Summarize the earlier conversation turns concisely, preserving key facts, "
    "decisions, and user details needed to continue the session."
)


def _message_text(msg: BaseMessage) -> str:
    content: Any = getattr(msg, "content", "")
    if isinstance(content, list):
        return "".join(str(b.get("text") or "") if isinstance(b, dict) else str(b) for b in content)
    return str(content or "")


def _lc_to_chat(messages: Sequence[BaseMessage]) -> list[ChatMessage]:
    role_map = {"system": "system", "human": "user", "ai": "assistant", "tool": "tool"}
    return [
        ChatMessage(role=role_map.get(m.type, m.type), content=_message_text(m)) for m in messages
    ]


def _chat_to_lc(messages: Sequence[ChatMessage]) -> list[BaseMessage]:
    out: list[BaseMessage] = []
    for msg in messages:
        if msg.role == "system":
            out.append(SystemMessage(content=msg.content))
        elif msg.role == "user":
            out.append(HumanMessage(content=msg.content))
        else:
            out.append(AIMessage(content=msg.content))
    return out


class LLMSummarizer:
    """Summarizes older turns with the agent's chat model for ``strategy: summarize``."""

    def __init__(self, model: BaseChatModel) -> None:
        self._model = model

    async def summarize(self, messages: Sequence[ChatMessage]) -> str:
        transcript = "\n".join(f"{m.role}: {m.content}" for m in messages)
        reply = await self._model.ainvoke(
            [SystemMessage(content=_SUMMARIZE_SYSTEM), HumanMessage(content=transcript)],
            config={"tags": ["agentship:internal", "langsmith:nostream"]},
        )
        return _message_text(reply).strip()


async def select_short_term_messages(
    short_term: ShortTermMemory | None, messages: Sequence[BaseMessage]
) -> list[BaseMessage]:
    """Run ``short_term`` over ``messages`` without mutating the checkpointed history."""
    if short_term is None or not messages:
        return list(messages)
    selected = await short_term.select(_lc_to_chat(messages))
    return _chat_to_lc(selected)


def make_short_term(spec: MemorySpec | None, model: BaseChatModel) -> ShortTermMemory | None:
    """Build the configured :class:`ShortTermMemory` strategy, or ``None`` if unset."""
    if spec is None or spec.short_term is None:
        return None
    summarizer = LLMSummarizer(model) if spec.short_term.strategy == "summarize" else None
    return build_short_term_memory(spec.short_term, summarizer=summarizer)
