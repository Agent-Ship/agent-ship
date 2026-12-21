"""Short-term and long-term memory contracts, data models, and capability checks."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from agentship.errors import CapabilityError
from pydantic import BaseModel, ConfigDict, Field, field_validator

if TYPE_CHECKING:
    from agentship.spec import LongTermMemorySpec

MemoryStatus = Literal["active", "superseded", "retracted"]


def _utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class ChatMessage:
    """Minimal role/content message passed through :class:`ShortTermMemory`."""

    role: str
    content: str


class MemoryScope(BaseModel):
    """Caller identity partitioning every long-term memory operation."""

    model_config = ConfigDict(frozen=True)

    tenant_id: str
    user_id: str
    agent_id: str | None = None
    session_id: str | None = None

    @field_validator("tenant_id", "user_id")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("tenant_id and user_id must be non-empty")
        return cleaned


class MemoryCapabilities(BaseModel):
    """Capabilities honestly declared by a :class:`LongTermMemory` store."""

    model_config = ConfigDict(frozen=True)

    vector_search: bool = False
    built_in_extraction: bool = False
    bitemporal: bool = False
    history: bool = False


class MemoryRecord(BaseModel):
    """One durable user fact with bitemporal fields reserved for #115."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    tenant_id: str = ""
    user_id: str = ""
    agent_id: str | None = None
    session_id: str | None = None
    content: str
    kind: str = "fact"
    key: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None
    score: float | None = None
    recorded_at: datetime = Field(default_factory=_utcnow)
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    supersedes: str | None = None
    status: MemoryStatus = "active"


@runtime_checkable
class ShortTermMemory(Protocol):
    """Selects or compacts a session's messages into the context sent to the model."""

    async def select(self, messages: Sequence[ChatMessage]) -> list[ChatMessage]: ...


@runtime_checkable
class Summarizer(Protocol):
    """Summarizes older turns into a concise recap for :class:`SummarizingMemory`."""

    async def summarize(self, messages: Sequence[ChatMessage]) -> str: ...


@runtime_checkable
class Embedder(Protocol):
    """Maps text to a dense float vector for semantic memory search."""

    async def embed(self, text: str) -> list[float]: ...


@runtime_checkable
class FactExtractor(Protocol):
    """Extracts durable user facts from a completed turn."""

    async def extract(self, user_text: str, assistant_text: str) -> list[MemoryRecord]: ...


@runtime_checkable
class LongTermMemory(Protocol):
    """Vendor-neutral cross-session memory contract scoped by :class:`MemoryScope`."""

    capabilities: MemoryCapabilities

    async def add(self, scope: MemoryScope, record: MemoryRecord | str) -> MemoryRecord: ...

    async def search(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 5,
        as_of: datetime | None = None,
        include_superseded: bool = False,
    ) -> list[MemoryRecord]: ...

    async def get(self, scope: MemoryScope, record_id: str) -> MemoryRecord | None: ...

    async def list(
        self,
        scope: MemoryScope,
        *,
        limit: int = 50,
        include_superseded: bool = False,
    ) -> list[MemoryRecord]: ...

    async def update(
        self,
        scope: MemoryScope,
        record_id: str,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord | None: ...

    async def delete(self, scope: MemoryScope, *, record_id: str | None = None) -> int: ...

    async def history(self, scope: MemoryScope, record_id: str) -> list[MemoryRecord]: ...


def coerce_record(record: MemoryRecord | str) -> MemoryRecord:
    """Normalize a string or :class:`MemoryRecord` into a :class:`MemoryRecord`."""
    return MemoryRecord(content=record) if isinstance(record, str) else record


def validate_store_capabilities(
    spec: LongTermMemorySpec, caps: MemoryCapabilities, store_name: str
) -> None:
    """Fail fast if ``spec`` asks for a capability that ``store_name`` does not declare."""
    if (spec.require_vector_search or spec.embedding_model) and not caps.vector_search:
        raise CapabilityError(f"memory store {store_name!r} does not support vector_search")
    if spec.require_bitemporal and not caps.bitemporal:
        raise CapabilityError(f"memory store {store_name!r} does not support bitemporal records")
