"""Background runs: the lifecycle of a ``/v1/tasks`` task — who owns it, where it is, who holds it.

A task is one agent turn that runs without holding an HTTP request open. The agent's progress is
not kept here: it is the LangGraph checkpoint thread of the task's session, saved after every step
(ADR-0003). This module keeps only the task's lifecycle, so it can be shown, stopped and resumed.

Lifecycle::

    pending ──claim──▶ running ──▶ completed | failed | paused (HITL interrupt)
                          │
                       :stop ──▶ stopping ──(step boundary)──▶ stopped ──:resume──▶ pending

A worker holds a running task under a **lease** it renews. A worker that dies stops renewing; once
the lease lapses, the next :meth:`TaskStore.claim` hands the task out again in ``resume`` mode, so
it continues from its last checkpoint instead of starting over.

Two stores share one contract: :class:`InMemoryTaskStore` (dev, tests — dies with the process) and
:class:`PostgresTaskStore` (the ``agent_tasks`` table beside the checkpoints, claimed with
``FOR UPDATE SKIP LOCKED`` so several workers can share one queue).
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol

from agentship.context import Caller

if TYPE_CHECKING:  # psycopg is the optional [postgres] extra of agentship-core
    from psycopg import AsyncConnection

TaskState = Literal[
    "pending", "running", "stopping", "stopped", "paused", "completed", "failed", "cancelled"
]

#: States a task can be resumed from. ``failed`` is included because a failed durable run keeps
#: its checkpoints: resuming retries from the step that failed, not from the beginning.
RESUMABLE: frozenset[str] = frozenset({"stopped", "paused", "failed"})
#: States a task never leaves on its own.
TERMINAL: frozenset[str] = frozenset({"completed", "cancelled"})


@dataclass
class TaskRecord:
    """One background run and everything needed to run it again in another process."""

    id: str
    tenant_id: str
    user_id: str
    agent: str
    input: str
    session_id: str
    scopes: list[str] = field(default_factory=list)
    status: TaskState = "pending"
    #: ``run`` starts the turn; ``resume`` continues the session's checkpoint thread.
    mode: Literal["run", "resume"] = "run"
    resume_value: Any = None
    result: Any = None
    resume_token: dict | None = None
    interrupt: dict | None = None
    error: str | None = None
    attempts: int = 0
    worker_id: str | None = None
    lease_expires_at: float | None = None
    stop_requested: bool = False
    #: A ``:cancel`` of a running task: it stops like ``:stop`` but ends ``cancelled``.
    cancel_requested: bool = False
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def caller(self) -> Caller:
        """The identity the task was created by — the turn runs as that caller, never wider."""
        return Caller(tenant_id=self.tenant_id, user_id=self.user_id, scopes=frozenset(self.scopes))

    @classmethod
    def new(cls, caller: Caller, agent: str, text: str, session_id: str | None) -> TaskRecord:
        """A fresh ``pending`` task owned by ``caller``; the session is minted if absent.

        Minted here rather than left empty because the session IS the checkpoint thread: a task
        without one could be stopped but never resumed.
        """
        return cls(
            id=uuid.uuid4().hex,
            tenant_id=caller.tenant_id,
            user_id=caller.user_id,
            scopes=sorted(caller.scopes),
            agent=agent,
            input=text,
            session_id=session_id or uuid.uuid4().hex,
        )


class TaskStore(Protocol):
    """Where task rows live. Every transition is conditional, so two writers cannot both win."""

    async def create(self, record: TaskRecord) -> None:
        """Insert a new task."""

    async def get(self, task_id: str) -> TaskRecord | None:
        """Return a task by id, or ``None``."""

    async def for_tenant(self, tenant_id: str) -> list[TaskRecord]:
        """Every task owned by ``tenant_id``, oldest first."""

    async def claim(self, worker_id: str, lease_seconds: float) -> TaskRecord | None:
        """Take the oldest runnable task — ``pending``, or held under a lapsed lease — or ``None``.

        A task re-claimed from a lapsed lease comes back with ``mode="resume"``: its previous
        worker died partway, so the turn continues from its checkpoint rather than restarting.
        """

    async def heartbeat(self, task_id: str, worker_id: str, lease_seconds: float) -> bool | None:
        """Renew the lease; report whether a stop was asked for (``None``: lease lost)."""

    async def finish(self, task_id: str, worker_id: str, **fields: Any) -> TaskRecord | None:
        """Write the outcome and release the lease — only if ``worker_id`` still holds it."""

    async def request_stop(self, task_id: str, *, cancel: bool = False) -> TaskRecord | None:
        """``pending`` → ``stopped``/``cancelled``; ``running`` → ``stopping``; else ``None``."""

    async def request_resume(self, task_id: str, resume_value: Any = None) -> TaskRecord | None:
        """A resumable task → ``pending`` in ``resume`` mode. ``None`` if it was not resumable."""

    async def cancel_idle(self, task_id: str) -> TaskRecord | None:
        """A ``stopped``/``paused``/``failed`` task → ``cancelled``. ``None`` otherwise."""


class InMemoryTaskStore:
    """The no-database store: a dict guarded by a lock. Single-process; a restart forgets it."""

    def __init__(self) -> None:
        """Start empty."""
        self._rows: dict[str, TaskRecord] = {}
        self._lock = asyncio.Lock()

    def _touch(self, record: TaskRecord, **fields: Any) -> TaskRecord:
        for key, value in fields.items():
            setattr(record, key, value)
        record.updated_at = time.time()
        return replace(record)

    async def create(self, record: TaskRecord) -> None:
        """Insert ``record`` (a copy, so a caller mutating theirs cannot change the store)."""
        async with self._lock:
            self._rows[record.id] = replace(record)

    async def get(self, task_id: str) -> TaskRecord | None:
        """Return a copy of the task, or ``None``."""
        row = self._rows.get(task_id)
        return replace(row) if row else None

    async def for_tenant(self, tenant_id: str) -> list[TaskRecord]:
        """Every task owned by ``tenant_id``, in creation order."""
        return [replace(r) for r in self._rows.values() if r.tenant_id == tenant_id]

    async def claim(self, worker_id: str, lease_seconds: float) -> TaskRecord | None:
        """Claim the oldest pending task, or one whose worker's lease has lapsed."""
        now = time.time()
        async with self._lock:
            for row in self._rows.values():
                lapsed = row.lease_expires_at is not None and row.lease_expires_at < now
                if row.status == "stopping" and lapsed:
                    # Its worker died after the stop was asked for: the user wanted it stopped,
                    # and the checkpoint is where the run got to. Settle it rather than re-run.
                    self._touch(row, status="stopped", worker_id=None, lease_expires_at=None)
            for row in sorted(self._rows.values(), key=lambda r: r.created_at):
                lapsed = row.lease_expires_at is not None and row.lease_expires_at < now
                if row.status == "pending" or (row.status == "running" and lapsed):
                    return self._touch(
                        row,
                        mode="resume" if row.status == "running" else row.mode,
                        status="running",
                        worker_id=worker_id,
                        lease_expires_at=now + lease_seconds,
                        attempts=row.attempts + 1,
                    )
        return None

    async def heartbeat(self, task_id: str, worker_id: str, lease_seconds: float) -> bool | None:
        """Renew the lease if ``worker_id`` still holds the task; report a pending stop."""
        async with self._lock:
            row = self._rows.get(task_id)
            if row is None or row.worker_id != worker_id:
                return None
            row.lease_expires_at = time.time() + lease_seconds
            return row.stop_requested

    async def finish(self, task_id: str, worker_id: str, **fields: Any) -> TaskRecord | None:
        """Write the outcome if ``worker_id`` still holds the task, releasing its lease."""
        async with self._lock:
            row = self._rows.get(task_id)
            if row is None or row.worker_id != worker_id:
                return None
            return self._touch(row, worker_id=None, lease_expires_at=None, **fields)

    async def request_stop(self, task_id: str, *, cancel: bool = False) -> TaskRecord | None:
        """Stop a pending task now, or flag a running one so its worker drains it."""
        async with self._lock:
            row = self._rows.get(task_id)
            if row is None:
                return None
            if row.status == "pending":
                return self._touch(row, status="cancelled" if cancel else "stopped")
            if row.status in ("running", "stopping"):
                return self._touch(
                    row,
                    status="stopping",
                    stop_requested=True,
                    cancel_requested=row.cancel_requested or cancel,
                )
            return None

    async def request_resume(self, task_id: str, resume_value: Any = None) -> TaskRecord | None:
        """Queue a resumable task to continue from its checkpoint."""
        async with self._lock:
            row = self._rows.get(task_id)
            if row is None or row.status not in RESUMABLE:
                return None
            return self._touch(
                row,
                status="pending",
                mode="resume",
                resume_value=resume_value,
                stop_requested=False,
                cancel_requested=False,
                error=None,
                interrupt=None,
            )

    async def cancel_idle(self, task_id: str) -> TaskRecord | None:
        """Cancel a task that is not running."""
        async with self._lock:
            row = self._rows.get(task_id)
            if row is None or row.status not in RESUMABLE:
                return None
            return self._touch(row, status="cancelled")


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
    "extract(epoch FROM created_at), extract(epoch FROM updated_at)"
)
_JSON_FIELDS = ("resume_value", "result", "resume_token", "interrupt")


def _jsonable(value: Any) -> Any:
    """``value`` if it survives JSON, else its ``str`` — a result must never fail to be recorded."""
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return str(value)
    return value


def _row(row: tuple | None) -> TaskRecord | None:
    if row is None:
        return None
    (tid, tenant, user, scopes, agent, text, session, status, mode, resume_value, result,
     token, interrupt, error, attempts, worker, lease, stop, cancel, created,
     updated) = row  # fmt: skip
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
    )


class PostgresTaskStore:
    """:class:`TaskStore` on the ``agent_tasks`` table — shared by every worker and API replica.

    One autocommit connection, opened on first use and serialised by a lock, like the tool ledger.
    Each transition is a single conditional ``UPDATE … RETURNING``, so the database — not this
    process — decides which of two racing writers wins.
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
        """Claim the oldest runnable row with ``FOR UPDATE SKIP LOCKED``.

        ``SKIP LOCKED`` is what lets several workers poll one table: each skips rows another
        worker's claim is holding instead of waiting on them, so no row is ever claimed twice.
        """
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
            params.append(Jsonb(_jsonable(value)) if key in _JSON_FIELDS else value)
        return await self._one(
            f"UPDATE {TASKS_TABLE} SET {', '.join(sets)} WHERE id = %s AND worker_id = %s "
            f"RETURNING {_COLUMNS}",
            (*params, task_id, worker_id),
        )

    async def request_stop(self, task_id: str, *, cancel: bool = False) -> TaskRecord | None:
        """Stop a pending row at once, or flag a running one for its worker to drain."""
        return await self._one(
            f"UPDATE {TASKS_TABLE} SET "
            "status = CASE WHEN status = 'pending' THEN (CASE WHEN %s THEN 'cancelled' "
            "ELSE 'stopped' END) ELSE 'stopping' END, "
            "stop_requested = (status <> 'pending'), "
            "cancel_requested = cancel_requested OR %s, updated_at = clock_timestamp() "
            "WHERE id = %s AND status IN ('pending', 'running', 'stopping') "
            f"RETURNING {_COLUMNS}",
            (cancel, cancel, task_id),
        )

    async def request_resume(self, task_id: str, resume_value: Any = None) -> TaskRecord | None:
        """Queue a resumable row to continue from its checkpoint."""
        from psycopg.types.json import Jsonb

        return await self._one(
            f"UPDATE {TASKS_TABLE} SET status = 'pending', mode = 'resume', resume_value = %s, "
            "stop_requested = false, cancel_requested = false, error = NULL, interrupt = NULL, "
            "updated_at = clock_timestamp() WHERE id = %s AND status = ANY(%s) "
            f"RETURNING {_COLUMNS}",
            (Jsonb(_jsonable(resume_value)), task_id, sorted(RESUMABLE)),
        )

    async def cancel_idle(self, task_id: str) -> TaskRecord | None:
        """Cancel a row that is not running."""
        return await self._one(
            f"UPDATE {TASKS_TABLE} SET status = 'cancelled', updated_at = clock_timestamp() "
            f"WHERE id = %s AND status = ANY(%s) RETURNING {_COLUMNS}",
            (task_id, sorted(RESUMABLE)),
        )


async def create_tasks_table(conninfo: str) -> None:
    """Apply :data:`TASKS_DDL`. Idempotent; called only from the gated migration."""
    from psycopg import AsyncConnection

    async with await AsyncConnection.connect(conninfo, autocommit=True) as conn:
        await conn.execute(TASKS_DDL)


def open_task_store(conninfo: str | None) -> TaskStore:
    """The store for this environment: Postgres when ``conninfo`` is set, else in-memory.

    The same ``AGENT_SESSION_STORE_URI`` that decides the checkpointer and the tool ledger, so a
    task row and the checkpoints it resumes from can never live in different places.
    """
    return PostgresTaskStore(conninfo) if conninfo else InMemoryTaskStore()
