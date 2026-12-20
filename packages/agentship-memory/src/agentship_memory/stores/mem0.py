"""Mem0 :class:`LongTermMemory` plugin (``agentship-memory[mem0]``)."""

from __future__ import annotations

import asyncio
import inspect
from datetime import datetime
from typing import TYPE_CHECKING, Any

from agentship.errors import AgentShipError

from ..contracts import (
    Embedder,
    MemoryCapabilities,
    MemoryRecord,
    MemoryScope,
    coerce_record,
)

if TYPE_CHECKING:
    from agentship.spec import LongTermMemorySpec


def _mem0_user_id(scope: MemoryScope) -> str:
    """Combine tenant and user so Mem0 never collides across tenants."""
    return f"{scope.tenant_id}:{scope.user_id}"


def _scope_kwargs(scope: MemoryScope) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"user_id": _mem0_user_id(scope)}
    if scope.agent_id is not None:
        kwargs["agent_id"] = scope.agent_id
    return kwargs


async def _call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    if inspect.iscoroutinefunction(fn):
        return await fn(*args, **kwargs)
    result = await asyncio.to_thread(fn, *args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def _uses_v2_filters(fn: Any) -> bool:
    try:
        return "filters" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return True


def _to_record(item: dict[str, Any], scope: MemoryScope) -> MemoryRecord:
    text = str(item.get("memory") or item.get("content") or "")
    meta = dict(item.get("metadata") or {})
    return MemoryRecord(
        id=str(item.get("id") or ""),
        tenant_id=scope.tenant_id,
        user_id=scope.user_id,
        agent_id=scope.agent_id,
        session_id=scope.session_id,
        content=text,
        metadata=meta,
        score=float(item["score"]) if item.get("score") is not None else None,
    )


def _items(resp: Any) -> list[dict[str, Any]]:
    if isinstance(resp, dict):
        return list(resp.get("results") or [])
    if isinstance(resp, list):
        return list(resp)
    return []


class Mem0MemoryStore:
    """Mem0-backed :class:`LongTermMemory`; uses Mem0's built-in fact extraction."""

    capabilities = MemoryCapabilities(
        vector_search=True,
        built_in_extraction=True,
        bitemporal=False,
        history=True,
    )

    def __init__(self, *, client: Any = None, config: dict[str, Any] | None = None) -> None:
        self._client = client
        self._owns_client = client is None
        self._config = config

    @classmethod
    def from_spec(
        cls,
        spec: LongTermMemorySpec,
        *,
        conninfo: str | None = None,
        embedder: Embedder | None = None,
    ) -> Mem0MemoryStore:
        """Instantiate from ``spec.options`` (passed as Mem0 config when present)."""
        return cls(config=dict(spec.options) if spec.options else None)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from mem0 import Memory as Mem0Memory
        except ImportError as exc:
            raise AgentShipError(
                'Mem0 store requires the mem0 extra: pip install "agentship-memory[mem0]"'
            ) from exc
        self._client = (
            Mem0Memory.from_config(self._config) if self._config is not None else Mem0Memory()
        )
        return self._client

    async def add(self, scope: MemoryScope, record: MemoryRecord | str) -> MemoryRecord:
        is_raw = isinstance(record, str)
        rec = coerce_record(record)
        client = self._get_client()
        kwargs = _scope_kwargs(scope)
        if rec.metadata:
            kwargs["metadata"] = rec.metadata
        if not is_raw and "infer" in inspect.signature(client.add).parameters:
            kwargs["infer"] = False
        resp = await _call(client.add, rec.content, **kwargs)
        items = _items(resp)
        if items:
            return _to_record(items[0], scope)
        return rec.model_copy(
            update={
                "tenant_id": scope.tenant_id,
                "user_id": scope.user_id,
                "agent_id": scope.agent_id,
                "session_id": scope.session_id,
            }
        )

    async def search(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 5,
        as_of: datetime | None = None,
        include_superseded: bool = False,
    ) -> list[MemoryRecord]:
        client = self._get_client()
        if _uses_v2_filters(client.search):
            resp = await _call(client.search, query, filters=_scope_kwargs(scope), top_k=limit)
        else:
            resp = await _call(client.search, query, limit=limit, **_scope_kwargs(scope))
        return [_to_record(item, scope) for item in _items(resp)][:limit]

    async def get(self, scope: MemoryScope, record_id: str) -> MemoryRecord | None:
        # Filter via get_all so Mem0's global get(id) can never leak across scopes.
        for rec in await self.list(scope, limit=1000):
            if rec.id == record_id:
                return rec
        return None

    async def list(
        self,
        scope: MemoryScope,
        *,
        limit: int = 50,
        include_superseded: bool = False,
    ) -> list[MemoryRecord]:
        client = self._get_client()
        if _uses_v2_filters(client.get_all):
            resp = await _call(client.get_all, filters=_scope_kwargs(scope), top_k=limit)
        else:
            resp = await _call(client.get_all, **_scope_kwargs(scope))
        return [_to_record(item, scope) for item in _items(resp)][:limit]

    async def update(
        self,
        scope: MemoryScope,
        record_id: str,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord | None:
        existing = await self.get(scope, record_id)
        if existing is None:
            return None
        client = self._get_client()
        await _call(client.update, record_id, content)
        return existing.model_copy(
            update={
                "content": content,
                "metadata": existing.metadata if metadata is None else metadata,
            }
        )

    async def delete(self, scope: MemoryScope, *, record_id: str | None = None) -> int:
        client = self._get_client()
        if record_id is not None:
            if await self.get(scope, record_id) is None:
                return 0
            await _call(client.delete, record_id)
            return 1
        existing = await self.list(scope, limit=1000)
        if not existing:
            return 0
        await _call(client.delete_all, **_scope_kwargs(scope))
        return len(existing)

    async def history(self, scope: MemoryScope, record_id: str) -> list[MemoryRecord]:
        if await self.get(scope, record_id) is None:
            return []
        client = self._get_client()
        entries = await _call(client.history, record_id)
        records: list[MemoryRecord] = []
        for entry in _items(entries):
            text = str(entry.get("new_memory") or entry.get("memory") or "")
            records.append(
                MemoryRecord(
                    id=str(entry.get("memory_id") or record_id),
                    tenant_id=scope.tenant_id,
                    user_id=scope.user_id,
                    agent_id=scope.agent_id,
                    content=text,
                )
            )
        return records

    async def aclose(self) -> None:
        """Close the owned Mem0 vector-store client if open (releases local Qdrant locks)."""
        if not self._owns_client or self._client is None:
            return
        client, self._client = self._client, None
        vs_client = getattr(getattr(client, "vector_store", None), "client", None)
        close = getattr(vs_client, "close", None)
        if callable(close):
            await asyncio.to_thread(close)
