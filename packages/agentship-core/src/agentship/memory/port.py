"""The vendor-free long-term memory port and its in-memory default.

A :class:`Memory` store keeps user facts across sessions, partitioned strictly by
``(tenant_id, user_id)`` (:attr:`~agentship.context.RunContext.memory_scope`) so a fact learned
in one session is recalled in the next without ever crossing a user or tenant boundary.

:class:`MemoryRecord` reserves optional bitemporal fields (``recorded_at``, ``valid_from``,
``valid_to``, ``supersedes``, ``status``, ``key``) and :meth:`Memory.recall` accepts ``as_of``
and ``include_superseded`` so longitudinal memory (#115) can layer on top of this port without
breaking changes.
"""

from __future__ import annotations

import math
import re
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

#: Canonical long-term memory partition key: ``(tenant_id, user_id)``.
MemoryScope = tuple[str, str]

#: Lifecycle status of a memory record (reserved for longitudinal supersession in #115).
MemoryStatus = Literal["active", "superseded", "retracted"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _utc_now() -> datetime:
    return datetime.now(UTC)


class MemoryRecord(BaseModel):
    """One persisted fact scoped to a single ``(tenant_id, user_id)``."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    tenant_id: str = "default"
    user_id: str = ""
    content: str
    kind: str = "fact"
    key: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None
    score: float | None = None
    recorded_at: datetime = Field(default_factory=_utc_now)
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    supersedes: str | None = None
    status: MemoryStatus = "active"


@runtime_checkable
class Embedder(Protocol):
    """Optional text-to-vector port used by vector-capable memory stores."""

    async def embed(self, text: str) -> list[float]:
        """Return a dense vector embedding for ``text``."""
        ...


@runtime_checkable
class FactExtractor(Protocol):
    """Turns a completed turn into durable :class:`MemoryRecord` items to store."""

    async def extract(self, user_text: str, assistant_text: str) -> list[MemoryRecord]:
        """Extract durable user facts from one turn (empty list if nothing to remember)."""
        ...


@runtime_checkable
class Memory(Protocol):
    """Cross-session long-term memory port, strictly partitioned by ``(tenant_id, user_id)``."""

    async def store(self, scope: MemoryScope, record: MemoryRecord) -> MemoryRecord:
        """Persist ``record`` under ``scope`` (overriding ``tenant_id``/``user_id`` from scope)."""
        ...

    async def recall(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 5,
        as_of: datetime | None = None,
        include_superseded: bool = False,
    ) -> list[MemoryRecord]:
        """Return up to ``limit`` relevant records for ``scope``, ranked best-first."""
        ...

    async def forget(self, scope: MemoryScope, *, record_id: str | None = None) -> int:
        """Delete one record (when ``record_id`` is set) or all records in ``scope``."""
        ...


def _validate_scope(scope: MemoryScope) -> MemoryScope:
    tenant_id, user_id = scope
    if not tenant_id or not user_id:
        raise ValueError(f"memory scope requires non-empty (tenant_id, user_id), got {scope!r}")
    return (tenant_id, user_id)


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _lexical_score(query: str, content: str) -> float:
    q_tokens = set(_TOKEN_RE.findall(query.lower()))
    c_tokens = set(_TOKEN_RE.findall(content.lower()))
    if not q_tokens or not c_tokens:
        return 0.0
    return len(q_tokens & c_tokens) / len(q_tokens)


def _is_valid_at(record: MemoryRecord, as_of: datetime) -> bool:
    if record.valid_from is not None and record.valid_from > as_of:
        return False
    if record.valid_to is not None and record.valid_to <= as_of:
        return False
    return True


class InMemoryStore:
    """Process-local :class:`Memory` implementation for dev, offline runs, and tests.

    Ranks by cosine similarity when embeddings are present and falls back to lexical token overlap
    (with recency tie-breaking) when no embedder is configured.
    """

    def __init__(self, *, embedder: Embedder | None = None) -> None:
        self._embedder = embedder
        self._records: dict[MemoryScope, list[MemoryRecord]] = {}

    async def store(self, scope: MemoryScope, record: MemoryRecord) -> MemoryRecord:
        tenant_id, user_id = _validate_scope(scope)
        embedding = record.embedding
        if embedding is None and self._embedder is not None:
            embedding = await self._embedder.embed(record.content)
        stored = record.model_copy(
            update={"tenant_id": tenant_id, "user_id": user_id, "embedding": embedding}
        )
        bucket = self._records.setdefault((tenant_id, user_id), [])
        for idx, existing in enumerate(bucket):
            if existing.id == stored.id:
                bucket[idx] = stored
                return stored
        bucket.append(stored)
        return stored

    async def recall(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 5,
        as_of: datetime | None = None,
        include_superseded: bool = False,
    ) -> list[MemoryRecord]:
        scope = _validate_scope(scope)
        bucket = self._records.get(scope, ())
        if not bucket or limit <= 0:
            return []
        candidates = [
            rec
            for rec in bucket
            if (include_superseded or rec.status == "active")
            and (as_of is None or _is_valid_at(rec, as_of))
        ]
        if not candidates:
            return []
        query_vec = await self._embedder.embed(query) if self._embedder is not None else None
        scored: list[tuple[float, datetime, MemoryRecord]] = []
        for rec in candidates:
            if query_vec is not None and rec.embedding is not None:
                score = _cosine(query_vec, rec.embedding)
            else:
                score = _lexical_score(query, rec.content)
            scored.append((score, rec.recorded_at, rec))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [rec.model_copy(update={"score": score}) for score, _, rec in scored[:limit]]

    async def forget(self, scope: MemoryScope, *, record_id: str | None = None) -> int:
        scope = _validate_scope(scope)
        bucket = self._records.get(scope)
        if not bucket:
            return 0
        if record_id is None:
            count = len(bucket)
            del self._records[scope]
            return count
        kept = [rec for rec in bucket if rec.id != record_id]
        removed = len(bucket) - len(kept)
        if kept:
            self._records[scope] = kept
        else:
            del self._records[scope]
        return removed

    def clear(self) -> None:
        """Drop all stored records across every scope (intended for tests)."""
        self._records.clear()


#: Process-wide default in-memory store, matching ``MEMORY_LEDGER`` / ``_MEMORY_SAVER``.
IN_MEMORY_STORE = InMemoryStore()

#: Optional per-task memory override so callers/tests can inject a specific :class:`Memory` store.
current_memory: ContextVar[Memory | None] = ContextVar("current_memory", default=None)


def get_memory() -> Memory | None:
    """Return the active :class:`Memory` override for the current task, or ``None``."""
    return current_memory.get()
