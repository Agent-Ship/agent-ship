"""Tests for PostgresMemoryStore, pgvector DDL, open_memory_store, and migration 0003."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

import pytest
from agentship.errors import AgentShipError
from agentship.memory import (
    IN_MEMORY_STORE,
    MEMORY_TABLE,
    InMemoryStore,
    Memory,
    MemoryRecord,
    PostgresMemoryStore,
    create_memory_table,
    current_memory,
    memory_ddl,
    open_memory_store,
)


class _FakeCursor:
    def __init__(self, rows: list[tuple[Any, ...]] | None = None, rowcount: int = 0) -> None:
        self._rows = rows or []
        self.rowcount = rowcount

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class _FakeConnection:
    def __init__(
        self,
        *,
        rows: list[tuple[Any, ...]] | None = None,
        rowcount: int = 0,
        error: BaseException | None = None,
    ) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self._rows = rows or []
        self._rowcount = rowcount
        self._error = error

    async def execute(self, query: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
        self.calls.append((query, params))
        if self._error is not None:
            raise self._error
        return _FakeCursor(self._rows, self._rowcount)


class _StubEmbedder:
    async def embed(self, text: str) -> list[float]:
        return [1.0, 0.0] if "penicillin" in text.lower() else [0.0, 1.0]


def test_memory_ddl_and_protocol():
    stmts = memory_ddl(dimensions=768)
    joined = "\n".join(stmts)
    assert "CREATE EXTENSION IF NOT EXISTS vector" in joined
    assert f"CREATE TABLE IF NOT EXISTS {MEMORY_TABLE}" in joined
    assert "vector(768)" in joined
    for col in ("tenant_id", "user_id", "recorded_at", "valid_from", "valid_to", "supersedes"):
        assert col in joined
    with pytest.raises(ValueError, match="dimensions"):
        memory_ddl(dimensions=0)
    assert isinstance(PostgresMemoryStore("postgresql://unused"), Memory)


async def test_store_forces_scope_and_formats_vector():
    conn = _FakeConnection()
    store = PostgresMemoryStore("postgresql://unused", embedder=_StubEmbedder(), connection=conn)
    rec = MemoryRecord(tenant_id="spoof", user_id="victim", content="Allergic to penicillin")
    saved = await store.store(("acme", "alice"), rec)

    assert (saved.tenant_id, saved.user_id, saved.embedding) == ("acme", "alice", [1.0, 0.0])
    sql, params = conn.calls[0]
    assert f"INSERT INTO {MEMORY_TABLE}" in sql
    assert "WHERE agent_memories.tenant_id = EXCLUDED.tenant_id" in sql
    assert params[1:3] == ("acme", "alice") and params[7] == "[1,0]"


async def test_recall_with_embedder_uses_pgvector_and_bitemporal_filters():
    now = datetime(2026, 4, 1, tzinfo=UTC)
    row = (
        "id1",
        "acme",
        "alice",
        "Metformin 500mg",
        "medication",
        "med:met",
        {},
        now,
        None,
        None,
        None,
        "active",
        0.92,
    )
    conn = _FakeConnection(rows=[row])
    store = PostgresMemoryStore("postgresql://unused", embedder=_StubEmbedder(), connection=conn)

    hits = await store.recall(("acme", "alice"), "penicillin", limit=3, as_of=now)
    assert len(hits) == 1 and hits[0].content == "Metformin 500mg"
    assert hits[0].score == pytest.approx(0.92)
    sql, params = conn.calls[0]
    assert "embedding <=> %s::vector" in sql and "tenant_id = %s AND user_id = %s" in sql
    assert "status = 'active'" in sql and "valid_from IS NULL OR valid_from <= %s" in sql
    assert "valid_to IS NULL OR valid_to > %s" in sql
    assert params == ("[1,0]", "acme", "alice", now, now, "[1,0]", 3)


async def test_recall_without_embedder_falls_back_to_full_text():
    conn = _FakeConnection(rows=[])
    store = PostgresMemoryStore("postgresql://unused", connection=conn)
    await store.recall(("acme", "alice"), "metformin", include_superseded=True)

    sql, params = conn.calls[0]
    assert "ts_rank_cd" in sql
    assert "status = 'active'" not in sql
    assert params == ("metformin", "acme", "alice", 5)


async def test_forget_scopes_delete_to_tenant_and_user():
    conn = _FakeConnection(rowcount=2)
    store = PostgresMemoryStore("postgresql://unused", connection=conn)
    assert await store.forget(("acme", "alice")) == 2
    assert await store.forget(("acme", "alice"), record_id="rec-1") == 2

    assert conn.calls[0][1] == ("acme", "alice")
    assert conn.calls[1][1] == ("acme", "alice", "rec-1")


async def test_missing_table_raises_actionable_migration_error():
    class UndefinedTable(Exception):
        pass

    conn = _FakeConnection(error=UndefinedTable("relation does not exist"))
    store = PostgresMemoryStore("postgresql://unused", connection=conn)
    with pytest.raises(AgentShipError, match="agentship db upgrade --allow-migrations"):
        await store.recall(("acme", "alice"), "hi")


async def test_open_memory_store_routing_and_override():
    async with open_memory_store("memory", None) as s:
        assert s is IN_MEMORY_STORE
    with pytest.raises(AgentShipError, match="AGENT_SESSION_STORE_URI"):
        async with open_memory_store("postgres", None):
            pass
    custom = InMemoryStore()
    token = current_memory.set(custom)
    try:
        async with open_memory_store("postgres", None) as s:
            assert s is custom
    finally:
        current_memory.reset(token)


def test_migration_0003_is_registered():
    from agentship_cli.migrations import REGISTERED_MIGRATIONS

    versions = [m.version for m in REGISTERED_MIGRATIONS]
    assert "0003_agent_memories" in versions


async def test_live_postgres_pgvector_roundtrip():
    """Runs only when AGENTSHIP_TEST_POSTGRES_URI has the pgvector extension installed."""
    uri = os.environ.get("AGENTSHIP_TEST_POSTGRES_URI")
    if not uri:
        pytest.skip("AGENTSHIP_TEST_POSTGRES_URI not set")
    from psycopg import AsyncConnection

    async with await AsyncConnection.connect(uri, autocommit=True) as conn:
        cur = await conn.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'")
        if await cur.fetchone() is None:
            pytest.skip("pgvector extension not available on test Postgres")
    await create_memory_table(uri, dimensions=2)
    store = PostgresMemoryStore(uri, embedder=_StubEmbedder())
    try:
        await store.forget(("t-live", "u1"))
        await store.forget(("t-live", "u2"))
        await store.store(("t-live", "u1"), MemoryRecord(content="Allergic to penicillin"))
        assert [r.content for r in await store.recall(("t-live", "u1"), "penicillin")] == [
            "Allergic to penicillin"
        ]
        assert await store.recall(("t-live", "u2"), "penicillin") == []
    finally:
        await store.forget(("t-live", "u1"))
        await store.aclose()
