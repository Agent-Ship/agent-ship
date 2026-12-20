"""Offline and live-mem0ai conformance and capability tests for :class:`Mem0MemoryStore`."""

from __future__ import annotations

import os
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
    """In-process stand-in matching mem0ai v2's real ``Memory`` signatures."""

    def __init__(self) -> None:
        self._items: dict[str, dict[str, Any]] = {}
        self._history: dict[str, list[dict[str, Any]]] = {}

    def add(self, messages: str, *, user_id: str, agent_id: str | None = None, metadata=None):
        rid = uuid.uuid4().hex
        item = {
            "id": rid,
            "memory": messages,
            "user_id": user_id,
            "agent_id": agent_id,
            "metadata": dict(metadata or {}),
        }
        self._items[rid] = item
        self._history[rid] = [{"memory_id": rid, "new_memory": messages}]
        return {"results": [item]}

    def _for_filters(self, filters: dict[str, Any] | None) -> list[dict[str, Any]]:
        f = filters or {}
        uid, aid = f.get("user_id"), f.get("agent_id")
        return [
            item
            for item in self._items.values()
            if (uid is None or item["user_id"] == uid) and (aid is None or item["agent_id"] == aid)
        ]

    def search(self, query: str, *, filters: dict[str, Any] | None = None, top_k: int = 20):
        q = query.lower()
        hits = [it for it in self._for_filters(filters) if q in it["memory"].lower()]
        return {"results": [{**h, "score": 1.0} for h in hits[:top_k]]}

    def get_all(self, *, filters: dict[str, Any] | None = None, top_k: int = 20):
        return {"results": self._for_filters(filters)[:top_k]}

    def update(self, memory_id: str, text: str):
        if memory_id in self._items:
            self._items[memory_id]["memory"] = text
            self._history.setdefault(memory_id, []).append(
                {"memory_id": memory_id, "new_memory": text}
            )
        return {"message": "updated"}

    def delete(self, memory_id: str):
        self._items.pop(memory_id, None)
        self._history.pop(memory_id, None)

    def delete_all(self, *, user_id: str, agent_id: str | None = None):
        for item in self._for_filters({"user_id": user_id, "agent_id": agent_id}):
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


async def test_mem0_passes_conformance_live(tmp_path):
    """Runs against real mem0ai OSS Memory + Qdrant + OpenAI when AGENTSHIP_TEST_LIVE_MEM0=1."""
    if os.environ.get("AGENTSHIP_TEST_LIVE_MEM0") != "1" or not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("Set AGENTSHIP_TEST_LIVE_MEM0=1 and OPENAI_API_KEY to run live mem0 test")
    cfg = {
        "llm": {"provider": "openai", "config": {"model": "gpt-4o-mini"}},
        "vector_store": {
            "provider": "qdrant",
            "config": {"path": str(tmp_path / "qdrant"), "collection_name": "agentship_conf"},
        },
        "history_db_path": str(tmp_path / "history.db"),
    }
    store = Mem0MemoryStore(config=cfg)
    try:
        await run_long_term_conformance(store, prefix="mem0live")
        # Also exercise Mem0's real built-in LLM extraction on a raw exchange string.
        from agentship_memory import MemoryScope

        scope = MemoryScope(tenant_id="mem0live-ext", user_id="u1")
        extracted = await store.add(
            scope, "User: I am severely allergic to penicillin.\nAssistant: Noted."
        )
        assert "penicillin" in extracted.content.lower()
        hits = await store.search(scope, "allergies", limit=3)
        assert any("penicillin" in h.content.lower() for h in hits)
        await store.delete(scope)
    finally:
        await store.aclose()
