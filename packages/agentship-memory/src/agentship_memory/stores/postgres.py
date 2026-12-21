"""Self-hosted Postgres + pgvector :class:`LongTermMemory` store."""

from __future__ import annotations

import asyncio
import json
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
    from psycopg import AsyncConnection

MEMORY_TABLE = "agent_memories"

_NOT_MIGRATED = (
    f"the memory table {MEMORY_TABLE!r} does not exist — run "
    "`agentship db upgrade --allow-migrations` against AGENT_SESSION_STORE_URI."
)

_SELECT_COLS = (
    "id, tenant_id, user_id, agent_id, session_id, content, kind, key, metadata, "
    "recorded_at, valid_from, valid_to, supersedes, status"
)


def memory_ddl(dimensions: int = 1536, *, pgvector: bool = True) -> tuple[str, ...]:
    """Return idempotent DDL statements for ``agent_memories`` (pgvector when available)."""
    if dimensions < 1:
        raise ValueError(f"embedding dimensions must be >= 1, got {dimensions}")
    embed_col = f"vector({dimensions})" if pgvector else "double precision[]"
    head = ("CREATE EXTENSION IF NOT EXISTS vector",) if pgvector else ()
    table = (
        f"CREATE TABLE IF NOT EXISTS {MEMORY_TABLE} ("
        "id text PRIMARY KEY, tenant_id text NOT NULL, user_id text NOT NULL, "
        "agent_id text, session_id text, content text NOT NULL, "
        "kind text NOT NULL DEFAULT 'fact', key text, "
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
    meta = json.loads(row[8]) if isinstance(row[8], str) else (row[8] or {})
    return MemoryRecord(
        id=row[0],
        tenant_id=row[1],
        user_id=row[2],
        agent_id=row[3],
        session_id=row[4],
        content=row[5],
        kind=row[6],
        key=row[7],
        metadata=meta,
        recorded_at=row[9],
        valid_from=row[10],
        valid_to=row[11],
        supersedes=row[12],
        status=row[13],
        score=float(row[14]) if len(row) > 14 and row[14] is not None else None,
    )


def _scope_where(scope: MemoryScope) -> tuple[list[str], list[Any]]:
    clauses = ["tenant_id = %s", "user_id = %s"]
    params: list[Any] = [scope.tenant_id, scope.user_id]
    if scope.agent_id is not None:
        clauses.append("agent_id = %s")
        params.append(scope.agent_id)
    return clauses, params


class PostgresMemoryStore:
    """Self-hosted :class:`LongTermMemory` backed by Postgres + pgvector (or FTS fallback)."""

    capabilities = MemoryCapabilities(
        vector_search=True,
        built_in_extraction=False,
        bitemporal=True,
        history=False,
    )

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

    @classmethod
    def from_spec(
        cls,
        spec: LongTermMemorySpec,
        *,
        conninfo: str | None = None,
        embedder: Embedder | None = None,
    ) -> PostgresMemoryStore:
        """Instantiate from ``spec`` using ``conninfo`` or ``spec.options['uri']``."""
        uri = spec.options.get("uri") or conninfo
        if not uri:
            raise AgentShipError(
                "memory.long_term.store is 'postgres' but AGENT_SESSION_STORE_URI is not set."
            )
        return cls(str(uri), embedder=embedder)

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

    async def add(self, scope: MemoryScope, record: MemoryRecord | str) -> MemoryRecord:
        rec = coerce_record(record)
        embedding = rec.embedding
        if embedding is None and self._embedder is not None:
            embedding = await self._embedder.embed(rec.content)
        stored = rec.model_copy(
            update={
                "tenant_id": scope.tenant_id,
                "user_id": scope.user_id,
                "agent_id": scope.agent_id or rec.agent_id,
                "session_id": scope.session_id or rec.session_id,
                "embedding": embedding,
            }
        )
        emb_expr = "%s::vector" if embedding is not None else "%s"
        await self._execute(
            f"INSERT INTO {MEMORY_TABLE} "
            "(id, tenant_id, user_id, agent_id, session_id, content, kind, key, metadata, "
            "embedding, recorded_at, valid_from, valid_to, supersedes, status) "
            f"VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, {emb_expr}, %s, %s, %s, %s, %s) "
            "ON CONFLICT (id) DO UPDATE SET "
            "content = EXCLUDED.content, kind = EXCLUDED.kind, key = EXCLUDED.key, "
            "metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding, "
            "valid_from = EXCLUDED.valid_from, valid_to = EXCLUDED.valid_to, "
            "supersedes = EXCLUDED.supersedes, status = EXCLUDED.status "
            f"WHERE {MEMORY_TABLE}.tenant_id = EXCLUDED.tenant_id "
            f"AND {MEMORY_TABLE}.user_id = EXCLUDED.user_id",
            (
                stored.id,
                stored.tenant_id,
                stored.user_id,
                stored.agent_id,
                stored.session_id,
                stored.content,
                stored.kind,
                stored.key,
                json.dumps(stored.metadata),
                _format_vector(embedding),
                stored.recorded_at,
                stored.valid_from,
                stored.valid_to,
                stored.supersedes,
                stored.status,
            ),
        )
        return stored

    async def search(
        self,
        scope: MemoryScope,
        query: str,
        *,
        limit: int = 5,
        as_of: datetime | None = None,
        include_superseded: bool = False,
    ) -> list[MemoryRecord]:
        clauses, filter_params = _scope_where(scope)
        if not include_superseded:
            clauses.append("status = 'active'")
        if as_of is not None:
            clauses.append("(valid_from IS NULL OR valid_from <= %s)")
            clauses.append("(valid_to IS NULL OR valid_to > %s)")
            filter_params.extend([as_of, as_of])
        where_sql = " AND ".join(clauses)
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
        return [_row_to_record(row) for row in await cur.fetchall()]

    async def get(self, scope: MemoryScope, record_id: str) -> MemoryRecord | None:
        clauses, params = _scope_where(scope)
        clauses.append("id = %s")
        params.append(record_id)
        cur = await self._execute(
            f"SELECT {_SELECT_COLS} FROM {MEMORY_TABLE} WHERE {' AND '.join(clauses)}",
            tuple(params),
        )
        row = await cur.fetchone()
        return _row_to_record(row) if row is not None else None

    async def list(
        self,
        scope: MemoryScope,
        *,
        limit: int = 50,
        include_superseded: bool = False,
    ) -> list[MemoryRecord]:
        clauses, params = _scope_where(scope)
        if not include_superseded:
            clauses.append("status = 'active'")
        params.append(limit)
        cur = await self._execute(
            f"SELECT {_SELECT_COLS} FROM {MEMORY_TABLE} WHERE {' AND '.join(clauses)} "
            "ORDER BY recorded_at DESC LIMIT %s",
            tuple(params),
        )
        return [_row_to_record(row) for row in await cur.fetchall()]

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
        updated = existing.model_copy(
            update={
                "content": content,
                "metadata": existing.metadata if metadata is None else metadata,
                "embedding": None,
            }
        )
        return await self.add(scope, updated)

    async def delete(self, scope: MemoryScope, *, record_id: str | None = None) -> int:
        clauses, params = _scope_where(scope)
        if record_id is not None:
            clauses.append("id = %s")
            params.append(record_id)
        cur = await self._execute(
            f"DELETE FROM {MEMORY_TABLE} WHERE {' AND '.join(clauses)}",
            tuple(params),
        )
        return int(cur.rowcount or 0)

    async def history(self, scope: MemoryScope, record_id: str) -> list[MemoryRecord]:
        raise NotImplementedError("PostgresMemoryStore does not track revision history yet (#115)")

    async def aclose(self) -> None:
        """Close the owned Postgres connection if open; safe to call twice."""
        conn, self._conn = self._conn, None
        if conn is not None and self._owns_conn:
            await conn.close()


async def create_memory_table(conninfo: str, *, dimensions: int = 1536) -> None:
    """Apply :func:`memory_ddl` idempotently; degrades cleanly when pgvector is absent."""
    from psycopg import AsyncConnection

    async with await AsyncConnection.connect(conninfo, autocommit=True) as conn:
        cur = await conn.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'")
        has_vector = await cur.fetchone() is not None
        for stmt in memory_ddl(dimensions, pgvector=has_vector):
            await conn.execute(stmt)
