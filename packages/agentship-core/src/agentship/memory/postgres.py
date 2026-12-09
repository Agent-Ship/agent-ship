"""Self-hosted Postgres + pgvector backing store for :class:`~agentship.memory.Memory`.

Persists cross-session memories in ``agent_memories`` alongside checkpoints and the tool ledger
(``AGENT_SESSION_STORE_URI``). ``psycopg`` is imported lazily so a bare install without the
``[postgres]`` extra keeps working. No external ``pgvector`` Python package is required: vectors
are passed as pgvector text literals cast with ``%s::vector``.

Table creation is gated behind ``agentship db upgrade --allow-migrations`` (migration
``0003_agent_memories``), never run silently on boot.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Any

from ..errors import AgentShipError
from .port import (
    IN_MEMORY_STORE,
    Embedder,
    Memory,
    MemoryRecord,
    MemoryScope,
    _validate_scope,
    get_memory,
)

if TYPE_CHECKING:
    from psycopg import AsyncConnection

MEMORY_TABLE = "agent_memories"

_NOT_MIGRATED = (
    f"the memory table {MEMORY_TABLE!r} does not exist — run "
    "`agentship db upgrade --allow-migrations` against AGENT_SESSION_STORE_URI."
)

_SELECT_COLS = (
    "id, tenant_id, user_id, content, kind, key, metadata, "
    "recorded_at, valid_from, valid_to, supersedes, status"
)


def memory_ddl(dimensions: int = 1536, *, pgvector: bool = True) -> tuple[str, ...]:
    """Return idempotent DDL statements for ``agent_memories`` (with pgvector when available)."""
    if dimensions < 1:
        raise ValueError(f"embedding dimensions must be >= 1, got {dimensions}")
    embed_col = f"vector({dimensions})" if pgvector else "double precision[]"
    head = ("CREATE EXTENSION IF NOT EXISTS vector",) if pgvector else ()
    table = (
        f"CREATE TABLE IF NOT EXISTS {MEMORY_TABLE} ("
        "id text PRIMARY KEY, tenant_id text NOT NULL, user_id text NOT NULL, "
        "content text NOT NULL, kind text NOT NULL DEFAULT 'fact', key text, "
        f"metadata jsonb NOT NULL DEFAULT '{{}}'::jsonb, embedding {embed_col}, "
        "recorded_at timestamptz NOT NULL DEFAULT now(), valid_from timestamptz, "
        "valid_to timestamptz, supersedes text, status text NOT NULL DEFAULT 'active' "
        "CHECK (status IN ('active', 'superseded', 'retracted')))"
    )
    return (
        *head,
        table,
        f"CREATE INDEX IF NOT EXISTS idx_{MEMORY_TABLE}_scope "
        f"ON {MEMORY_TABLE} (tenant_id, user_id, status)",
        f"CREATE INDEX IF NOT EXISTS idx_{MEMORY_TABLE}_key "
        f"ON {MEMORY_TABLE} (tenant_id, user_id, key) WHERE key IS NOT NULL",
    )


def _format_vector(vec: list[float] | None) -> str | None:
    if vec is None:
        return None
    return "[" + ",".join(f"{float(v):.8g}" for v in vec) + "]"


def _row_to_record(row: tuple[Any, ...]) -> MemoryRecord:
    meta = row[6]
    if isinstance(meta, str):
        meta = json.loads(meta)
    return MemoryRecord(
        id=row[0],
        tenant_id=row[1],
        user_id=row[2],
        content=row[3],
        kind=row[4],
        key=row[5],
        metadata=meta or {},
        recorded_at=row[7],
        valid_from=row[8],
        valid_to=row[9],
        supersedes=row[10],
        status=row[11],
        score=float(row[12]) if len(row) > 12 and row[12] is not None else None,
    )


class PostgresMemoryStore:
    """Self-hosted :class:`Memory` implementation over Postgres + pgvector."""

    def __init__(
        self,
        conninfo: str,
        *,
        embedder: Embedder | None = None,
        connection: Any = None,
    ) -> None:
        self._conninfo = conninfo
        self._embedder = embedder
        self._conn: AsyncConnection | None = connection
        self._owns_conn = connection is None
        self._connecting = asyncio.Lock()

    async def _connection(self) -> Any:
        async with self._connecting:
            if self._conn is None:
                from psycopg import AsyncConnection

                self._conn = await AsyncConnection.connect(self._conninfo, autocommit=True)
        return self._conn

    async def _execute(self, query: str, params: tuple[Any, ...]) -> Any:
        conn = await self._connection()
        try:
            return await conn.execute(query, params)
        except Exception as exc:
            if type(exc).__name__ == "UndefinedTable":
                raise AgentShipError(_NOT_MIGRATED) from exc
            raise

    async def store(self, scope: MemoryScope, record: MemoryRecord) -> MemoryRecord:
        tenant_id, user_id = _validate_scope(scope)
        embedding = record.embedding
        if embedding is None and self._embedder is not None:
            embedding = await self._embedder.embed(record.content)
        stored = record.model_copy(
            update={"tenant_id": tenant_id, "user_id": user_id, "embedding": embedding}
        )
        emb_expr = "%s::vector" if embedding is not None else "%s"
        await self._execute(
            f"INSERT INTO {MEMORY_TABLE} "
            "(id, tenant_id, user_id, content, kind, key, metadata, embedding, "
            "recorded_at, valid_from, valid_to, supersedes, status) "
            f"VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, {emb_expr}, %s, %s, %s, %s, %s) "
            "ON CONFLICT (id) DO UPDATE SET "
            "content = EXCLUDED.content, kind = EXCLUDED.kind, key = EXCLUDED.key, "
            "metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding, "
            "valid_from = EXCLUDED.valid_from, valid_to = EXCLUDED.valid_to, "
            "supersedes = EXCLUDED.supersedes, status = EXCLUDED.status "
            f"WHERE {MEMORY_TABLE}.tenant_id = EXCLUDED.tenant_id "
            f"AND {MEMORY_TABLE}.user_id = EXCLUDED.user_id",
            (
                stored.id,
                tenant_id,
                user_id,
                stored.content,
                stored.kind,
                stored.key,
                json.dumps(stored.metadata, default=str),
                _format_vector(stored.embedding),
                stored.recorded_at,
                stored.valid_from,
                stored.valid_to,
                stored.supersedes,
                stored.status,
            ),
        )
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
        tenant_id, user_id = _validate_scope(scope)
        if limit <= 0:
            return []
        where = ["tenant_id = %s", "user_id = %s"]
        filter_params: list[Any] = [tenant_id, user_id]
        if not include_superseded:
            where.append("status = 'active'")
        if as_of is not None:
            where.append("(valid_from IS NULL OR valid_from <= %s)")
            where.append("(valid_to IS NULL OR valid_to > %s)")
            filter_params.extend([as_of, as_of])
        where_sql = " AND ".join(where)

        if self._embedder is not None:
            q_vec = _format_vector(await self._embedder.embed(query))
            sql = (
                f"SELECT {_SELECT_COLS}, "
                "CASE WHEN embedding IS NULL THEN 0.0 ELSE 1.0 - (embedding <=> %s::vector) END "
                f"AS score FROM {MEMORY_TABLE} WHERE {where_sql} "
                "ORDER BY (embedding IS NULL), embedding <=> %s::vector, recorded_at DESC LIMIT %s"
            )
            params: tuple[Any, ...] = (q_vec, *filter_params, q_vec, limit)
        else:
            sql = (
                f"SELECT {_SELECT_COLS}, "
                "ts_rank_cd(to_tsvector('english', content), plainto_tsquery('english', %s)) "
                f"AS score FROM {MEMORY_TABLE} WHERE {where_sql} "
                "ORDER BY score DESC, recorded_at DESC LIMIT %s"
            )
            params = (query, *filter_params, limit)

        cur = await self._execute(sql, params)
        rows = await cur.fetchall()
        return [_row_to_record(row) for row in rows]

    async def forget(self, scope: MemoryScope, *, record_id: str | None = None) -> int:
        tenant_id, user_id = _validate_scope(scope)
        if record_id is None:
            cur = await self._execute(
                f"DELETE FROM {MEMORY_TABLE} WHERE tenant_id = %s AND user_id = %s",
                (tenant_id, user_id),
            )
        else:
            cur = await self._execute(
                f"DELETE FROM {MEMORY_TABLE} WHERE tenant_id = %s AND user_id = %s AND id = %s",
                (tenant_id, user_id, record_id),
            )
        return int(cur.rowcount or 0)

    async def aclose(self) -> None:
        """Close the connection if opened by this store; safe to call twice."""
        conn, self._conn = self._conn, None
        if conn is not None and self._owns_conn:
            await conn.close()


@asynccontextmanager
async def open_memory_store(
    store_kind: str,
    conninfo: str | None,
    *,
    embedder: Embedder | None = None,
) -> AsyncIterator[Memory]:
    """Yield the configured :class:`Memory` store, closing any Postgres connection on exit."""
    override = get_memory()
    if override is not None:
        yield override
        return
    if store_kind == "memory":
        yield IN_MEMORY_STORE
        return
    if not conninfo:
        raise AgentShipError(
            "memory.store is 'postgres' but AGENT_SESSION_STORE_URI is not set — "
            "point AGENT_SESSION_STORE_URI at a Postgres database with pgvector, or set "
            "memory.store: memory for in-process dev/test runs."
        )
    store = PostgresMemoryStore(conninfo, embedder=embedder)
    try:
        yield store
    finally:
        await store.aclose()


async def create_memory_table(conninfo: str, *, dimensions: int = 1536) -> None:
    """Apply :func:`memory_ddl` idempotently; degrades cleanly when pgvector is absent."""
    from psycopg import AsyncConnection

    async with await AsyncConnection.connect(conninfo, autocommit=True) as conn:
        cur = await conn.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'")
        has_vector = await cur.fetchone() is not None
        for stmt in memory_ddl(dimensions, pgvector=has_vector):
            await conn.execute(stmt)
