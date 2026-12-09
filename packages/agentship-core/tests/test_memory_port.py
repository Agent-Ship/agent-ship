"""Tests for the vendor-free Memory port, InMemoryStore, and MemorySpec."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from agentship import AgentSpec, MemorySpec, load_spec
from agentship.errors import SpecError
from agentship.memory import InMemoryStore, Memory, MemoryRecord, current_memory, get_memory


class _FakeEmbedder:
    """Deterministic unit-vector embedder for cosine ranking tests."""

    _VECTORS = {
        "penicillin": [1.0, 0.0, 0.0],
        "allergy": [0.9, 0.1, 0.0],
        "morning": [0.0, 1.0, 0.0],
        "workout": [0.0, 0.9, 0.1],
    }

    async def embed(self, text: str) -> list[float]:
        low = text.lower()
        for token, vec in self._VECTORS.items():
            if token in low:
                return vec
        return [0.0, 0.0, 1.0]


def test_in_memory_store_satisfies_memory_protocol():
    assert isinstance(InMemoryStore(), Memory)


async def test_store_and_recall_within_scope():
    store = InMemoryStore()
    scope = ("acme", "alice")
    saved = await store.store(scope, MemoryRecord(content="Allergic to penicillin"))
    await store.store(scope, MemoryRecord(content="Prefers morning check-ins"))

    assert saved.tenant_id == "acme"
    assert saved.user_id == "alice"

    hits = await store.recall(scope, "penicillin allergy", limit=2)
    assert len(hits) == 2
    assert hits[0].content == "Allergic to penicillin"
    assert hits[0].score is not None and hits[0].score > hits[1].score


async def test_strict_user_and_tenant_isolation():
    store = InMemoryStore()
    await store.store(("tenant-a", "alice"), MemoryRecord(content="Takes metformin 500mg"))
    await store.store(("tenant-a", "bob"), MemoryRecord(content="Prefers evening reminders"))
    await store.store(("tenant-b", "alice"), MemoryRecord(content="Runs 5k on Sundays"))

    assert [r.content for r in await store.recall(("tenant-a", "alice"), "metformin")] == [
        "Takes metformin 500mg"
    ]
    assert [r.content for r in await store.recall(("tenant-a", "bob"), "metformin")] == [
        "Prefers evening reminders"
    ]
    assert [r.content for r in await store.recall(("tenant-b", "alice"), "metformin")] == [
        "Runs 5k on Sundays"
    ]
    assert await store.recall(("tenant-c", "alice"), "metformin") == []


async def test_store_overwrites_record_tenant_and_user_from_scope():
    """A caller cannot spoof another tenant/user inside MemoryRecord fields."""
    store = InMemoryStore()
    rec = MemoryRecord(tenant_id="other", user_id="victim", content="Private note")
    saved = await store.store(("tenant-a", "alice"), rec)

    assert saved.tenant_id == "tenant-a"
    assert saved.user_id == "alice"
    assert await store.recall(("other", "victim"), "Private") == []


async def test_empty_scope_rejected():
    store = InMemoryStore()
    with pytest.raises(ValueError, match="non-empty"):
        await store.store(("", "alice"), MemoryRecord(content="x"))
    with pytest.raises(ValueError, match="non-empty"):
        await store.recall(("acme", ""), "x")


async def test_cosine_ranking_with_embedder():
    store = InMemoryStore(embedder=_FakeEmbedder())
    scope = ("acme", "alice")
    await store.store(scope, MemoryRecord(content="Prefers morning jogs"))
    await store.store(scope, MemoryRecord(content="Has penicillin sensitivity"))

    hits = await store.recall(scope, "drug allergy", limit=2)
    assert hits[0].content == "Has penicillin sensitivity"
    assert hits[0].score is not None and hits[0].score > 0.8


async def test_forget_single_record_and_whole_scope():
    store = InMemoryStore()
    scope = ("acme", "alice")
    r1 = await store.store(scope, MemoryRecord(content="Fact one"))
    await store.store(scope, MemoryRecord(content="Fact two"))
    await store.store(("acme", "bob"), MemoryRecord(content="Bob fact"))

    assert await store.forget(scope, record_id=r1.id) == 1
    assert await store.forget(scope, record_id=r1.id) == 0
    assert [r.content for r in await store.recall(scope, "Fact")] == ["Fact two"]

    assert await store.forget(scope) == 1
    assert await store.recall(scope, "Fact") == []
    assert len(await store.recall(("acme", "bob"), "Bob")) == 1


async def test_bitemporal_extension_points_for_issue_115():
    """Status and valid_from/valid_to filtering work now so #115 needs no port change."""
    store = InMemoryStore()
    scope = ("acme", "alice")
    jan, mar, apr = (
        datetime(2026, 1, 15, tzinfo=UTC),
        datetime(2026, 3, 15, tzinfo=UTC),
        datetime(2026, 4, 15, tzinfo=UTC),
    )
    old = await store.store(
        scope,
        MemoryRecord(
            content="Metformin 500mg",
            kind="medication",
            key="medication:metformin",
            valid_from=jan,
            valid_to=mar,
            status="superseded",
        ),
    )
    await store.store(
        scope,
        MemoryRecord(
            content="Metformin 1000mg",
            kind="medication",
            key="medication:metformin",
            valid_from=mar,
            supersedes=old.id,
        ),
    )
    assert [r.content for r in await store.recall(scope, "metformin")] == ["Metformin 1000mg"]
    feb_hits = await store.recall(
        scope, "metformin", as_of=jan + timedelta(days=20), include_superseded=True
    )
    assert [r.content for r in feb_hits] == ["Metformin 500mg"]
    assert [r.content for r in await store.recall(scope, "metformin", as_of=apr)] == [
        "Metformin 1000mg"
    ]


def test_memory_spec_defaults_and_yaml_loading(tmp_path: Path):
    spec_file = tmp_path / "coach.yaml"
    spec_file.write_text(
        "name: coach\nengine: echo\nmemory:\n"
        "  store: postgres\n  recall_limit: 8\n"
        "  embedding_model: ollama/nomic-embed-text\n  embedding_dimensions: 768\n"
    )
    assert load_spec(spec_file).memory == MemorySpec(
        store="postgres",
        recall_limit=8,
        embedding_model="ollama/nomic-embed-text",
        embedding_dimensions=768,
    )
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: bad\nengine: echo\nmemory:\n  provider: pinecone\n")
    with pytest.raises(SpecError, match="provider"):
        load_spec(bad)
    assert AgentSpec(name="plain").memory is None


def test_current_memory_contextvar():
    assert get_memory() is None
    store = InMemoryStore()
    token = current_memory.set(store)
    try:
        assert get_memory() is store
    finally:
        current_memory.reset(token)
    assert get_memory() is None
