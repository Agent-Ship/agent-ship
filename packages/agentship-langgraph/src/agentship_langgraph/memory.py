"""LangGraph turn wiring for cross-session long-term memory.

Before a turn, recalls relevant facts for ``ctx.memory_scope`` (``(tenant_id, user_id)``) and
formats them for injection into the prompt. After a completed turn, extracts durable user facts
via the agent's model and stores them under the same scope.

Both hooks are **fail-open**: a transient store or extraction error is logged and swallowed so a
memory fault never breaks a user's turn. Scoping never fails open — every store and recall call
passes ``ctx.memory_scope``, never ``session_id``.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from agentship.memory import Embedder, FactExtractor, MemoryRecord, open_memory_store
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
from langchain_core.messages import HumanMessage, SystemMessage

if TYPE_CHECKING:
    from agentship.context import RunContext
    from agentship.spec import MemorySpec
    from langchain_core.language_models.chat_models import BaseChatModel

_log = logging.getLogger("agentship.memory")

_EXTRACT_SYSTEM = (
    "Extract durable, user-specific facts worth remembering in future sessions "
    "(preferences, allergies, medications, goals, profile details) from the exchange below. "
    "Return ONLY a JSON array of short strings (or [] if there are none)."
)


def format_recalled_memories(records: list[MemoryRecord]) -> str | None:
    """Format recalled :class:`MemoryRecord` items into a system-prompt block, or ``None``."""
    lines = [f"- {rec.content.strip()}" for rec in records if rec.content.strip()]
    if not lines:
        return None
    return "Long-term memory for this user:\n" + "\n".join(lines)


class LiteLLMEmbedder:
    """Self-hosted or LiteLLM-routed :class:`Embedder` (e.g. ``ollama/nomic-embed-text``)."""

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
        content: Any = getattr(msg, "content", "")
        if isinstance(content, list):
            content = "".join(
                str(b.get("text") or "") if isinstance(b, dict) else str(b) for b in content
            )
        return _parse_extracted_facts(str(content or ""))


def _embedder_for(spec: MemorySpec) -> Embedder | None:
    return LiteLLMEmbedder(spec.embedding_model) if spec.embedding_model else None


def _capture_content(observer: Any) -> bool:
    return bool(getattr(observer, "capture_content", False))


async def recall_for_turn(
    spec: MemorySpec | None,
    conninfo: str | None,
    ctx: RunContext,
    query: str,
) -> list[MemoryRecord]:
    """Recall up to ``spec.recall_limit`` memories for ``ctx.memory_scope`` (fail-open)."""
    if spec is None or not spec.enabled:
        return []
    observer = get_observer()
    attrs: dict[str, Any] = {
        AS_MEMORY_STORE: spec.store,
        AS_MEMORY_LIMIT: spec.recall_limit,
    }
    if _capture_content(observer):
        attrs[OI_INPUT_VALUE] = query
    with observer.span(SPAN_MEMORY_RECALL, SpanKind.INTERNAL, attrs) as span:
        try:
            async with open_memory_store(
                spec.store, conninfo, embedder=_embedder_for(spec)
            ) as store:
                records = await store.recall(ctx.memory_scope, query, limit=spec.recall_limit)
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
    """Extract and store durable facts for ``ctx.memory_scope`` after a turn (fail-open)."""
    if spec is None or not spec.enabled or not spec.extract or extractor is None:
        return []
    if not assistant_text.strip():
        return []
    observer = get_observer()
    with observer.span(SPAN_MEMORY_WRITE, SpanKind.INTERNAL, {AS_MEMORY_STORE: spec.store}) as span:
        try:
            facts = await extractor.extract(user_text, assistant_text)
            saved: list[MemoryRecord] = []
            if facts:
                async with open_memory_store(
                    spec.store, conninfo, embedder=_embedder_for(spec)
                ) as store:
                    for fact in facts:
                        saved.append(await store.store(ctx.memory_scope, fact))
        except Exception as exc:  # noqa: BLE001 — memory extraction/write must never break a turn
            span.set_error(exc)
            _log.warning("memory write failed for agent=%s", ctx.agent_name, exc_info=True)
            return []
        span.set_attribute(AS_MEMORY_COUNT, len(saved))
        if _capture_content(observer):
            span.set_attribute(OI_OUTPUT_VALUE, json.dumps([r.content for r in saved]))
        return saved
