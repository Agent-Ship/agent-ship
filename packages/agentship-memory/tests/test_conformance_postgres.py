"""Unit and live-Postgres conformance tests for :class:`PostgresMemoryStore`."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

import pytest
from agentship.errors import AgentShipError
from agentship_memory import (
    MEMORY_TABLE,
    MemoryRecord,
    MemoryScope,
    PostgresMemoryStore,
    create_memory_table,
    memory_ddl,
    run_long_term_conformance,
)


class _FakeCursor:
    def __init__(self, rows: list[tuple[Any, ...]] | None = None, rowcount: int = 1) -> None:
        self._rows = rows or []
        self.rowcount = rowcount

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)

    async def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


class _FakeConn:
    def __init__(self, rows: list[tuple[Any, ...]] | None = None, error: Exception | None = None):
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self._rows = rows or []
        self._error = error

    async def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
        self.calls.append((sql, params))
        if self._error is not None:
            raise self._error
        return _FakeCursor(self._rows)

    async def close(self) -> None:
        pass


class _StubEmbedder:
    async def embed(self, text: str) -> list[float]:
        t = text.lower()
        if any(w in t for w in ("penicillin", "beta-lactam", "allergy")):
            return [1.0, 0.0]
        if any(w in t for w in ("coffee", "espresso", "oat")):
            return [0.0, 1.0]
        return [0.5, 0.5]


async def test_postgres_passes_conformance_on_live_db():
    """Runs against CI pgvector Postgres and proves the real vector path (not FTS fallback)."""
    uri = os.environ.get("AGENTSHIP_TEST_POSTGRES_URI")
    if not uri:
        pytest.skip("AGENTSHIP_TEST_POSTGRES_URI not set")
    from psycopg import AsyncConnection

    async with await AsyncConnection.connect(uri, autocommit=True) as conn:
        await conn.execute(f"DROP TABLE IF EXISTS {MEMORY_TABLE}")
    await create_memory_table(uri, dimensions=2)
    async with await AsyncConnection.connect(uri, autocommit=True) as conn:
        cur = await conn.execute(
            "SELECT udt_name FROM information_schema.columns "
            "WHERE table_name = %s AND column_name = 'embedding'",
            (MEMORY_TABLE,),
        )
        row = await cur.fetchone()
        assert row is not None and row[0] == "vector", f"expected pgvector column, got {row}"

    vec_store = PostgresMemoryStore(uri, embedder=_StubEmbedder())
    try:
        await run_long_term_conformance(vec_store, prefix="pgvec")
        # Pure vector search: query shares zero words with stored content.
        scope = MemoryScope(tenant_id="pgvec-sem", user_id="u1")
        await vec_store.delete(scope)
        await vec_store.add(scope, MemoryRecord(content="Severe reaction to penicillin"))
        await vec_store.add(scope, MemoryRecord(content="Drinks oat milk coffee"))
        hits = await vec_store.search(scope, "beta-lactam", limit=1)
        assert len(hits) == 1
        assert hits[0].content == "Severe reaction to penicillin"
        assert hits[0].score is not None and hits[0].score > 0.99
        await vec_store.delete(scope)
    finally:
        await vec_store.aclose()

    fts_store = PostgresMemoryStore(uri)
    try:
        await run_long_term_conformance(fts_store, prefix="pgfts")
    finally:
        await fts_store.aclose()


def test_memory_ddl_supports_pgvector_and_plain_postgres():
    vec_sql = "\n".join(memory_ddl(768, pgvector=True))
    assert "CREATE EXTENSION IF NOT EXISTS vector" in vec_sql
    assert "vector(768)" in vec_sql
    assert MEMORY_TABLE in vec_sql

    plain_sql = "\n".join(memory_ddl(768, pgvector=False))
    assert "CREATE EXTENSION" not in plain_sql
    assert "double precision[]" in plain_sql


async def test_postgres_store_enforces_scope_and_vector_sql():
    now = datetime.now(UTC)
    row = (
        "rec-1",
        "t1",
        "u1",
        None,
        None,
        "Allergic to penicillin",
        "fact",
        None,
        "{}",
        now,
        None,
        None,
        None,
        "active",
        0.95,
    )
    conn = _FakeConn(rows=[row])
    store = PostgresMemoryStore("postgresql://unused", embedder=_StubEmbedder(), connection=conn)
    scope = MemoryScope(tenant_id="t1", user_id="u1")

    saved = await store.add(scope, MemoryRecord(tenant_id="evil", user_id="other", content="Hi"))
    assert saved.tenant_id == "t1" and saved.user_id == "u1"
    insert_sql, insert_params = conn.calls[0]
    assert "INSERT INTO agent_memories" in insert_sql
    assert insert_params[1] == "t1" and insert_params[2] == "u1"

    hits = await store.search(scope, "penicillin", limit=3)
    assert [h.content for h in hits] == ["Allergic to penicillin"]
    assert "<=> %s::vector" in conn.calls[1][0]


async def test_postgres_missing_table_points_to_migration():
    UndefinedTable = type("UndefinedTable", (Exception,), {})
    store = PostgresMemoryStore("postgresql://unused", connection=_FakeConn(error=UndefinedTable()))
    with pytest.raises(AgentShipError, match="agentship db upgrade --allow-migrations"):
        await store.search(MemoryScope(tenant_id="t1", user_id="u1"), "anything")


def test_migration_0003_is_registered():
    from agentship_cli.migrations import REGISTERED_MIGRATIONS

    assert "0003_agent_memories" in [m.version for m in REGISTERED_MIGRATIONS]
