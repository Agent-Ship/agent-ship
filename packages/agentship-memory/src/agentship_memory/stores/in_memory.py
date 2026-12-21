"""In-process :class:`LongTermMemory` store for development and tests."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import TYPE_CHECKING, Any

from ..contracts import (
    Embedder,
    MemoryCapabilities,
    MemoryRecord,
    MemoryScope,
    coerce_record,
)

if TYPE_CHECKING:
    from agentship.spec import LongTermMemorySpec

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _lexical_score(query: str, text: str) -> float:
    q_tokens = set(_TOKEN_RE.findall(query.lower()))
    if not q_tokens:
        return 0.0
    t_tokens = set(_TOKEN_RE.findall(text.lower()))
    return len(q_tokens & t_tokens) / len(q_tokens)


def _scope_key(scope: MemoryScope) -> tuple[str, str]:
    return (scope.tenant_id, scope.user_id)


def _matches_agent(rec: MemoryRecord, scope: MemoryScope) -> bool:
    return scope.agent_id is None or rec.agent_id == scope.agent_id


def _visible(rec: MemoryRecord, *, as_of: datetime | None, include_superseded: bool) -> bool:
    if not include_superseded and rec.status != "active":
        return False
    if as_of is not None:
        if rec.valid_from is not None and rec.valid_from > as_of:
            return False
        if rec.valid_to is not None and rec.valid_to <= as_of:
            return False
    return True


class InMemoryStore:
    """In-process :class:`LongTermMemory` partitioned by ``(tenant_id, user_id)``."""

    capabilities = MemoryCapabilities(
        vector_search=True,
        built_in_extraction=False,
        bitemporal=True,
        history=True,
    )

    def __init__(self, *, embedder: Embedder | None = None) -> None:
        self._embedder = embedder
        self._rows: dict[tuple[str, str], dict[str, MemoryRecord]] = {}
        self._history: dict[tuple[str, str, str], list[MemoryRecord]] = {}

    @classmethod
    def from_spec(
        cls,
        spec: LongTermMemorySpec,
        *,
        conninfo: str | None = None,
        embedder: Embedder | None = None,
    ) -> InMemoryStore:
        """Return the shared process store when no embedder is set, else a fresh instance."""
        return IN_MEMORY_STORE if embedder is None else cls(embedder=embedder)

    async def add(self, scope: MemoryScope, record: MemoryRecord | str) -> MemoryRecord:
        rec = coerce_record(record)
        embedding = rec.embedding
        if embedding is None and self._embedder is not None:
            embedding = await self._embedder.embed(rec.content)
        stored = rec.model_copy(
            update={
                "tenant_id": scope.tenant_id,
                "user_id": scope.user_id,
                "agent_id": scope.agent_id or rec.agent_id,
                "session_id": scope.session_id or rec.session_id,
                "embedding": embedding,
            }
        )
        key = _scope_key(scope)
        self._rows.setdefault(key, {})[stored.id] = stored
        self._history.setdefault((*key, stored.id), []).append(stored)
        return stored

    async def search(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 5,
        as_of: datetime | None = None,
        include_superseded: bool = False,
    ) -> list[MemoryRecord]:
        bucket = self._rows.get(_scope_key(scope), {})
        candidates = [
            r
            for r in bucket.values()
            if _matches_agent(r, scope)
            and _visible(r, as_of=as_of, include_superseded=include_superseded)
        ]
        q_vec = await self._embedder.embed(query) if self._embedder is not None else None
        scored: list[tuple[float, MemoryRecord]] = []
        for rec in candidates:
            if q_vec is not None and rec.embedding is not None:
                score = _cosine(q_vec, rec.embedding)
            else:
                score = _lexical_score(query, rec.content)
            scored.append((score, rec.model_copy(update={"score": score})))
        scored.sort(key=lambda pair: (pair[0], pair[1].recorded_at), reverse=True)
        return [rec for _, rec in scored[:limit]]

    async def get(self, scope: MemoryScope, record_id: str) -> MemoryRecord | None:
        rec = self._rows.get(_scope_key(scope), {}).get(record_id)
        if rec is None or not _matches_agent(rec, scope):
            return None
        return rec

    async def list(
        self,
        scope: MemoryScope,
        *,
        limit: int = 50,
        include_superseded: bool = False,
    ) -> list[MemoryRecord]:
        bucket = self._rows.get(_scope_key(scope), {})
        items = [
            r
            for r in bucket.values()
            if _matches_agent(r, scope) and (include_superseded or r.status == "active")
        ]
        items.sort(key=lambda r: r.recorded_at, reverse=True)
        return items[:limit]

    async def update(
        self,
        scope: MemoryScope,
        record_id: str,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord | None:
        key = _scope_key(scope)
        existing = self._rows.get(key, {}).get(record_id)
        if existing is None or not _matches_agent(existing, scope):
            return None
        embedding = await self._embedder.embed(content) if self._embedder is not None else None
        updated = existing.model_copy(
            update={
                "content": content,
                "metadata": existing.metadata if metadata is None else metadata,
                "embedding": embedding,
            }
        )
        self._rows[key][record_id] = updated
        self._history.setdefault((*key, record_id), []).append(updated)
        return updated

    async def delete(self, scope: MemoryScope, *, record_id: str | None = None) -> int:
        key = _scope_key(scope)
        bucket = self._rows.get(key)
        if not bucket:
            return 0
        if record_id is not None:
            rec = bucket.get(record_id)
            if rec is None or not _matches_agent(rec, scope):
                return 0
            del bucket[record_id]
            self._history.pop((*key, record_id), None)
            return 1
        to_remove = [rid for rid, rec in bucket.items() if _matches_agent(rec, scope)]
        for rid in to_remove:
            del bucket[rid]
            self._history.pop((*key, rid), None)
        if not bucket:
            self._rows.pop(key, None)
        return len(to_remove)

    async def history(self, scope: MemoryScope, record_id: str) -> list[MemoryRecord]:
        entries = self._history.get((*_scope_key(scope), record_id), [])
        return [r for r in entries if _matches_agent(r, scope)]

    def clear(self) -> None:
        """Remove all records across every scope (intended for test teardown)."""
        self._rows.clear()
        self._history.clear()


#: Shared default in-process store for ``memory.long_term.store: memory``.
IN_MEMORY_STORE = InMemoryStore()
