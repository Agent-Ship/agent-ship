"""LangGraph turn wiring for short-term context selection and long-term memory."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from agentship.observability import SpanKind, get_observer
from agentship.observability.semconv import (
    AS_MEMORY_COUNT,
    AS_MEMORY_LIMIT,
    AS_MEMORY_STORE,
    OI_INPUT_VALUE,
    OI_OUTPUT_VALUE,
    SPAN_MEMORY_RECALL,
    SPAN_MEMORY_WRITE,
)
from agentship_memory import (
    ChatMessage,
    Embedder,
    FactExtractor,
    MemoryRecord,
    MemoryScope,
    ShortTermMemory,
    build_short_term_memory,
    check_long_term_store,
    open_long_term_memory,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

if TYPE_CHECKING:
    from agentship.context import RunContext
    from agentship.spec import LongTermMemorySpec, MemorySpec
    from langchain_core.language_models.chat_models import BaseChatModel

_log = logging.getLogger("agentship.memory")

_EXTRACT_SYSTEM = (
    "Extract durable, user-specific facts worth remembering in future sessions "
    "(preferences, allergies, medications, goals, profile details) from the exchange below. "
    "Return ONLY a JSON array of short strings (or [] if there are none)."
)

_SUMMARIZE_SYSTEM = (
    "Summarize the earlier conversation turns concisely, preserving key facts, "
    "decisions, and user details needed to continue the session."
)


def format_recalled_memories(records: list[MemoryRecord]) -> str | None:
    """Format recalled :class:`MemoryRecord` items into a system-prompt block, or ``None``."""
    lines = [f"- {rec.content.strip()}" for rec in records if rec.content.strip()]
    if not lines:
        return None
    return "Long-term memory for this user:\n" + "\n".join(lines)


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


def validate_memory_spec(spec: MemorySpec | None) -> None:
    """Fail fast at agent build time if the configured long-term store lacks required features."""
    if spec is not None and spec.long_term is not None:
        check_long_term_store(spec.long_term)


class LiteLLMEmbedder:
    """LiteLLM-routed :class:`Embedder` (e.g. ``ollama/nomic-embed-text``)."""

    def __init__(self, model: str) -> None:
        self._model = model

    async def embed(self, text: str) -> list[float]:
        import litellm

        resp = await litellm.aembedding(model=self._model, input=[text])
        return [float(v) for v in resp["data"][0]["embedding"]]


def _parse_extracted_facts(raw: str) -> list[MemoryRecord]:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    records: list[MemoryRecord] = []
    for item in parsed:
        if isinstance(item, str) and item.strip():
            records.append(MemoryRecord(content=item.strip()))
        elif isinstance(item, dict) and isinstance(item.get("content"), str):
            content = item["content"].strip()
            if content:
                records.append(
                    MemoryRecord(
                        content=content,
                        kind=str(item.get("kind") or "fact"),
                        key=item.get("key"),
                    )
                )
    return records


class LLMFactExtractor:
    """Extracts durable user facts from a completed turn using the agent's chat model."""

    def __init__(self, model: BaseChatModel) -> None:
        self._model = model

    async def extract(self, user_text: str, assistant_text: str) -> list[MemoryRecord]:
        if not user_text.strip():
            return []
        prompt = f"User: {user_text}\nAssistant: {assistant_text}"
        msg = await self._model.ainvoke(
            [SystemMessage(content=_EXTRACT_SYSTEM), HumanMessage(content=prompt)]
        )
        return _parse_extracted_facts(_message_text(msg))


def _embedder_for(spec: LongTermMemorySpec) -> Embedder | None:
    return LiteLLMEmbedder(spec.embedding_model) if spec.embedding_model else None


def _capture_content(observer: Any) -> bool:
    return bool(getattr(observer, "capture_content", False))


def _scope_for(ctx: RunContext) -> MemoryScope:
    tenant_id, user_id = ctx.memory_scope
    return MemoryScope(
        tenant_id=tenant_id,
        user_id=user_id,
        session_id=ctx.session_id or None,
    )


async def recall_for_turn(
    spec: MemorySpec | None,
    conninfo: str | None,
    ctx: RunContext,
    query: str,
) -> list[MemoryRecord]:
    """Recall up to ``recall_limit`` memories for ``ctx.memory_scope`` (fail-open)."""
    lt = spec.long_term if spec is not None else None
    if lt is None or not lt.enabled:
        return []
    observer = get_observer()
    attrs: dict[str, Any] = {AS_MEMORY_STORE: lt.store, AS_MEMORY_LIMIT: lt.recall_limit}
    if _capture_content(observer):
        attrs[OI_INPUT_VALUE] = query
    with observer.span(SPAN_MEMORY_RECALL, SpanKind.INTERNAL, attrs) as span:
        try:
            async with open_long_term_memory(
                lt, conninfo=conninfo, embedder=_embedder_for(lt)
            ) as store:
                records = await store.search(_scope_for(ctx), query, limit=lt.recall_limit)
        except Exception as exc:  # noqa: BLE001 — memory recall must never break a turn
            span.set_error(exc)
            _log.warning("memory recall failed for agent=%s", ctx.agent_name, exc_info=True)
            return []
        span.set_attribute(AS_MEMORY_COUNT, len(records))
        if _capture_content(observer):
            span.set_attribute(OI_OUTPUT_VALUE, json.dumps([r.content for r in records]))
        return records


async def write_after_turn(
    spec: MemorySpec | None,
    conninfo: str | None,
    ctx: RunContext,
    user_text: str,
    assistant_text: str,
    extractor: FactExtractor | None,
) -> list[MemoryRecord]:
    """Persist durable user facts after a completed turn (fail-open)."""
    lt = spec.long_term if spec is not None else None
    if lt is None or not lt.enabled or not lt.extract:
        return []
    if not assistant_text.strip():
        return []
    observer = get_observer()
    with observer.span(SPAN_MEMORY_WRITE, SpanKind.INTERNAL, {AS_MEMORY_STORE: lt.store}) as span:
        try:
            scope = _scope_for(ctx)
            saved: list[MemoryRecord] = []
            async with open_long_term_memory(
                lt, conninfo=conninfo, embedder=_embedder_for(lt)
            ) as store:
                if store.capabilities.built_in_extraction:
                    exchange = f"User: {user_text}\nAssistant: {assistant_text}"
                    saved.append(await store.add(scope, exchange))
                elif extractor is not None:
                    for fact in await extractor.extract(user_text, assistant_text):
                        saved.append(await store.add(scope, fact))
        except Exception as exc:  # noqa: BLE001 — memory write must never break a turn
            span.set_error(exc)
            _log.warning("memory write failed for agent=%s", ctx.agent_name, exc_info=True)
            return []
        span.set_attribute(AS_MEMORY_COUNT, len(saved))
        if _capture_content(observer):
            span.set_attribute(OI_OUTPUT_VALUE, json.dumps([r.content for r in saved]))
        return saved
