"""The Postgres task store: the ``agent_tasks`` table, shared by every worker and API replica."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from .store import RESUMABLE, TaskRecord, to_jsonable

if TYPE_CHECKING:  # psycopg is the optional [postgres] extra of agentship-core
    from psycopg import AsyncConnection


#: The Postgres store's table. Created by the gated ``0003_agent_tasks`` migration, never on boot.
TASKS_TABLE = "agent_tasks"

TASKS_DDL = f"""
CREATE TABLE IF NOT EXISTS {TASKS_TABLE} (
    id               text PRIMARY KEY,
    tenant_id        text NOT NULL,
    user_id          text NOT NULL,
    scopes           jsonb NOT NULL DEFAULT '[]',
    agent            text NOT NULL,
    input            text NOT NULL,
    session_id       text NOT NULL,
    status           text NOT NULL,
    mode             text NOT NULL DEFAULT 'run',
    resume_value     jsonb,
    result           jsonb,
    resume_token     jsonb,
    interrupt        jsonb,
    error            text,
    attempts         integer NOT NULL DEFAULT 0,
    worker_id        text,
    lease_expires_at timestamptz,
    stop_requested   boolean NOT NULL DEFAULT false,
    cancel_requested boolean NOT NULL DEFAULT false,
    created_at       timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at       timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS {TASKS_TABLE}_runnable
    ON {TASKS_TABLE} (status, created_at) WHERE status IN ('pending', 'running', 'stopping');
CREATE INDEX IF NOT EXISTS {TASKS_TABLE}_tenant ON {TASKS_TABLE} (tenant_id, created_at);
"""

_COLUMNS = (
    "id, tenant_id, user_id, scopes, agent, input, session_id, status, mode, resume_value, "
    "result, resume_token, interrupt, error, attempts, worker_id, "
    "extract(epoch FROM lease_expires_at), stop_requested, cancel_requested, "
    "extract(epoch FROM created_at), extract(epoch FROM updated_at), "
    "extract(epoch FROM stop_deadline)"
)
_JSON_FIELDS = ("resume_value", "result", "resume_token", "interrupt")


def _row(row: tuple | None) -> TaskRecord | None:
    if row is None:
        return None
    (tid, tenant, user, scopes, agent, text, session, status, mode, resume_value, result,
     token, interrupt, error, attempts, worker, lease, stop, cancel, created,
     updated, deadline) = row  # fmt: skip
    return TaskRecord(
        id=tid,
        tenant_id=tenant,
        user_id=user,
        scopes=list(scopes or []),
        agent=agent,
        input=text,
        session_id=session,
        status=status,
        mode=mode,
        resume_value=resume_value,
        result=result,
        resume_token=token,
        interrupt=interrupt,
        error=error,
        attempts=attempts,
        worker_id=worker,
        lease_expires_at=float(lease) if lease is not None else None,
        stop_requested=stop,
        cancel_requested=cancel,
        created_at=float(created),
        updated_at=float(updated),
        stop_deadline=float(deadline) if deadline is not None else None,
    )


class PostgresTaskStore:
    """:class:`TaskStore` on ``agent_tasks``, shared by every worker and replica.

    Each transition is one conditional ``UPDATE … RETURNING``, so the database settles races.
    """

    def __init__(self, conninfo: str) -> None:
        """Bind the connection string; nothing is opened until the first call."""
        self._conninfo = conninfo
        self._conn: AsyncConnection | None = None
        self._lock = asyncio.Lock()

    async def _fetch(self, query: str, params: tuple = ()) -> list[tuple]:
        from psycopg import AsyncConnection

        async with self._lock:
            if self._conn is None or self._conn.closed:
                self._conn = await AsyncConnection.connect(self._conninfo, autocommit=True)
            cur = await self._conn.execute(query, params)
            return await cur.fetchall() if cur.description else []

    async def _one(self, query: str, params: tuple = ()) -> TaskRecord | None:
        rows = await self._fetch(query, params)
        return _row(rows[0]) if rows else None

    async def aclose(self) -> None:
        """Close the connection if one was opened."""
        conn, self._conn = self._conn, None
        if conn is not None:
            await conn.close()

    async def create(self, record: TaskRecord) -> None:
        """Insert a new task row."""
        from psycopg.types.json import Jsonb

        await self._fetch(
            f"INSERT INTO {TASKS_TABLE} (id, tenant_id, user_id, scopes, agent, input, "
            "session_id, status, mode) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                record.id,
                record.tenant_id,
                record.user_id,
                Jsonb(record.scopes),
                record.agent,
                record.input,
                record.session_id,
                record.status,
                record.mode,
            ),
        )

    async def get(self, task_id: str) -> TaskRecord | None:
        """Return a task by id, or ``None``."""
        return await self._one(f"SELECT {_COLUMNS} FROM {TASKS_TABLE} WHERE id = %s", (task_id,))

    async def for_tenant(self, tenant_id: str) -> list[TaskRecord]:
        """Every task owned by ``tenant_id``, oldest first."""
        rows = await self._fetch(
            f"SELECT {_COLUMNS} FROM {TASKS_TABLE} WHERE tenant_id = %s ORDER BY created_at",
            (tenant_id,),
        )
        return [r for r in map(_row, rows) if r is not None]

    async def claim(self, worker_id: str, lease_seconds: float) -> TaskRecord | None:
        """Claim the oldest runnable row; ``FOR UPDATE SKIP LOCKED`` means no row is taken twice."""
        await self._fetch(
            f"UPDATE {TASKS_TABLE} SET status = 'stopped', worker_id = NULL, "
            "lease_expires_at = NULL, updated_at = clock_timestamp() "
            "WHERE status = 'stopping' AND lease_expires_at < clock_timestamp()"
        )
        return await self._one(
            f"UPDATE {TASKS_TABLE} t SET "
            "mode = CASE WHEN t.status = 'running' THEN 'resume' ELSE t.mode END, "
            "status = 'running', worker_id = %s, attempts = t.attempts + 1, "
            "lease_expires_at = clock_timestamp() + make_interval(secs => %s), "
            "updated_at = clock_timestamp() "
            f"WHERE t.id = (SELECT id FROM {TASKS_TABLE} WHERE status = 'pending' "
            "OR (status = 'running' AND lease_expires_at < clock_timestamp()) "
            "ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1) "
            f"RETURNING {_COLUMNS}",
            (worker_id, lease_seconds),
        )

    async def heartbeat(self, task_id: str, worker_id: str, lease_seconds: float) -> bool | None:
        """Renew the lease while ``worker_id`` holds the task; report a pending stop."""
        rows = await self._fetch(
            f"UPDATE {TASKS_TABLE} SET "
            "lease_expires_at = clock_timestamp() + make_interval(secs => %s) "
            "WHERE id = %s AND worker_id = %s RETURNING stop_requested",
            (lease_seconds, task_id, worker_id),
        )
        return bool(rows[0][0]) if rows else None

    async def finish(self, task_id: str, worker_id: str, **fields: Any) -> TaskRecord | None:
        """Write the outcome and release the lease, only if ``worker_id`` still holds it."""
        from psycopg.types.json import Jsonb

        sets = ["worker_id = NULL", "lease_expires_at = NULL", "updated_at = clock_timestamp()"]
        params: list[Any] = []
        for key, value in fields.items():
            sets.append(f"{key} = %s")
            params.append(Jsonb(to_jsonable(value)) if key in _JSON_FIELDS else value)
        return await self._one(
            f"UPDATE {TASKS_TABLE} SET {', '.join(sets)} WHERE id = %s AND worker_id = %s "
            f"RETURNING {_COLUMNS}",
            (*params, task_id, worker_id),
        )

    async def request_stop(
        self, task_id: str, *, cancel: bool = False, grace: float | None = None
    ) -> TaskRecord | None:
        """Stop a pending row at once, or flag a running one for its worker to drain."""
        return await self._one(
            f"UPDATE {TASKS_TABLE} SET "
            "status = CASE WHEN status = 'pending' THEN (CASE WHEN %s THEN 'cancelled' "
            "ELSE 'stopped' END) ELSE 'stopping' END, "
            "stop_requested = (status <> 'pending'), "
            "cancel_requested = cancel_requested OR %s, updated_at = clock_timestamp(), "
            "stop_deadline = CASE WHEN status <> 'pending' AND %s::float8 IS NOT NULL THEN "
            "LEAST(COALESCE(stop_deadline, 'infinity'), clock_timestamp() + "
            "make_interval(secs => %s::float8)) ELSE stop_deadline END "
            "WHERE id = %s AND status IN ('pending', 'running', 'stopping') "
            f"RETURNING {_COLUMNS}",
            (cancel, cancel, grace, grace, task_id),
        )

    async def request_resume(self, task_id: str, resume_value: Any = None) -> TaskRecord | None:
        """Queue a resumable row to continue from its checkpoint."""
        from psycopg.types.json import Jsonb

        return await self._one(
            f"UPDATE {TASKS_TABLE} SET status = 'pending', mode = 'resume', resume_value = %s, "
            "stop_requested = false, cancel_requested = false, stop_deadline = NULL, error = NULL, "
            "interrupt = NULL, "
            "updated_at = clock_timestamp() WHERE id = %s AND status = ANY(%s) "
            f"RETURNING {_COLUMNS}",
            (Jsonb(to_jsonable(resume_value)), task_id, sorted(RESUMABLE)),
        )

    async def cancel_idle(self, task_id: str) -> TaskRecord | None:
        """Cancel a row that is not running."""
        return await self._one(
            f"UPDATE {TASKS_TABLE} SET status = 'cancelled', updated_at = clock_timestamp() "
            f"WHERE id = %s AND status = ANY(%s) RETURNING {_COLUMNS}",
            (task_id, sorted(RESUMABLE)),
        )


#: Applied by the ``0004_agent_tasks_stop_deadline`` migration: the force-stop deadline.
TASKS_DDL_STOP_DEADLINE = (
    f"ALTER TABLE {TASKS_TABLE} ADD COLUMN IF NOT EXISTS stop_deadline timestamptz"
)


async def add_stop_deadline_column(conninfo: str) -> None:
    """Apply :data:`TASKS_DDL_STOP_DEADLINE`. Idempotent; called only from the gated migration."""
    from psycopg import AsyncConnection

    async with await AsyncConnection.connect(conninfo, autocommit=True) as conn:
        await conn.execute(TASKS_DDL_STOP_DEADLINE)


async def create_tasks_table(conninfo: str) -> None:
    """Apply :data:`TASKS_DDL`. Idempotent; called only from the gated migration."""
    from psycopg import AsyncConnection

    async with await AsyncConnection.connect(conninfo, autocommit=True) as conn:
        await conn.execute(TASKS_DDL)
