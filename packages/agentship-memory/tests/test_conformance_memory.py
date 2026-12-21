"""Conformance, capability-gate, YAML spec, and plugin registry tests for InMemoryStore."""

from __future__ import annotations

import pytest
from agentship.errors import CapabilityError
from agentship.memory import MEMORY_STORES, resolve_memory_store
from agentship.spec import AgentSpec, LongTermMemorySpec, MemorySpec, load_spec
from agentship_memory import (
    InMemoryStore,
    MemoryCapabilities,
    MemoryRecord,
    MemoryScope,
    check_long_term_store,
    run_long_term_conformance,
)


class _StubEmbedder:
    async def embed(self, text: str) -> list[float]:
        t = text.lower()
        return [1.0 if "allergy" in t or "penicillin" in t else 0.0, 1.0 if "coffee" in t else 0.0]


async def test_in_memory_store_passes_conformance():
    await run_long_term_conformance(InMemoryStore(), prefix="mem")


async def test_in_memory_store_vector_ranking():
    store = InMemoryStore(embedder=_StubEmbedder())
    scope = MemoryScope(tenant_id="t1", user_id="u1")
    await store.add(scope, MemoryRecord(content="Likes oat milk coffee"))
    await store.add(scope, MemoryRecord(content="Severe penicillin reaction"))
    hits = await store.search(scope, "penicillin allergy", limit=1)
    assert [h.content for h in hits] == ["Severe penicillin reaction"]


def test_entry_points_register_builtin_stores():
    for name in ("memory", "postgres", "mem0"):
        assert name in MEMORY_STORES
        assert resolve_memory_store(name) is not None


def test_external_plugin_registers_without_core_edit():
    class _CustomStore(InMemoryStore):
        capabilities = MemoryCapabilities(vector_search=False, bitemporal=False)

    MEMORY_STORES.register("custom-test-store", _CustomStore)
    try:
        assert resolve_memory_store("custom-test-store") is _CustomStore
        spec = LongTermMemorySpec(store="custom-test-store", require_vector_search=True)
        with pytest.raises(CapabilityError, match="vector_search"):
            check_long_term_store(spec)
        spec_bi = LongTermMemorySpec(store="custom-test-store", require_bitemporal=True)
        with pytest.raises(CapabilityError, match="bitemporal"):
            check_long_term_store(spec_bi)
    finally:
        MEMORY_STORES._providers.pop("custom-test-store", None)


def test_yaml_spec_accepts_short_and_long_term_memory(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text(
        "name: care-bot\n"
        "model: openai/gpt-4o-mini\n"
        "memory:\n"
        "  short_term: {strategy: summarize, max_tokens: 4000, keep_recent: 6}\n"
        "  long_term: {store: mem0, recall_limit: 8, options: {collection: patients}}\n"
    )
    spec = load_spec(path)
    assert isinstance(spec, AgentSpec)
    assert isinstance(spec.memory, MemorySpec)
    assert spec.memory.short_term is not None
    assert spec.memory.short_term.strategy == "summarize"
    assert spec.memory.short_term.max_tokens == 4000
    assert spec.memory.long_term is not None
    assert spec.memory.long_term.store == "mem0"
    assert spec.memory.long_term.options == {"collection": "patients"}
