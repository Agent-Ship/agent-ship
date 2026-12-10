"""Offline conformance and capability tests for :class:`Mem0MemoryStore`."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from agentship.errors import CapabilityError
from agentship.spec import LongTermMemorySpec
from agentship_memory import (
    Mem0MemoryStore,
    check_long_term_store,
    run_long_term_conformance,
)


class _FakeMem0Client:
    """In-process stand-in matching Mem0's client API for offline conformance runs."""

    def __init__(self) -> None:
        self._items: dict[str, dict[str, Any]] = {}
        self._history: dict[str, list[dict[str, Any]]] = {}

    def add(self, text: str, *, user_id: str, agent_id: str | None = None, metadata=None):
        rid = uuid.uuid4().hex
        item = {
            "id": rid,
            "memory": text,
            "user_id": user_id,
            "agent_id": agent_id,
            "metadata": dict(metadata or {}),
        }
        self._items[rid] = item
        self._history[rid] = [{"memory_id": rid, "new_memory": text}]
        return {"results": [item]}

    def _for_scope(self, user_id: str, agent_id: str | None = None) -> list[dict[str, Any]]:
        return [
            item
            for item in self._items.values()
            if item["user_id"] == user_id and (agent_id is None or item["agent_id"] == agent_id)
        ]

    def search(self, query: str, *, user_id: str, agent_id: str | None = None, limit: int = 5):
        q = query.lower()
        hits = [it for it in self._for_scope(user_id, agent_id) if q in it["memory"].lower()]
        return {"results": [{**h, "score": 1.0} for h in hits[:limit]]}

    def get_all(self, *, user_id: str, agent_id: str | None = None):
        return {"results": self._for_scope(user_id, agent_id)}

    def update(self, memory_id: str, data: str):
        if memory_id in self._items:
            self._items[memory_id]["memory"] = data
            self._history.setdefault(memory_id, []).append(
                {"memory_id": memory_id, "new_memory": data}
            )
        return {"message": "updated"}

    def delete(self, memory_id: str):
        self._items.pop(memory_id, None)
        self._history.pop(memory_id, None)

    def delete_all(self, *, user_id: str, agent_id: str | None = None):
        for item in self._for_scope(user_id, agent_id):
            self._items.pop(item["id"], None)
            self._history.pop(item["id"], None)

    def history(self, memory_id: str):
        return list(self._history.get(memory_id, []))


async def test_mem0_store_passes_conformance_offline():
    store = Mem0MemoryStore(client=_FakeMem0Client())
    assert store.capabilities.built_in_extraction is True
    assert store.capabilities.bitemporal is False
    await run_long_term_conformance(store, prefix="mem0")


def test_mem0_rejects_bitemporal_requirement():
    spec = LongTermMemorySpec(store="mem0", require_bitemporal=True)
    with pytest.raises(CapabilityError, match="bitemporal"):
        check_long_term_store(spec)
