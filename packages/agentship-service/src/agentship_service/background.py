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

:class:`InMemoryTaskStore` is the no-database store (dev, tests — dies with the process).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

from agentship.context import Caller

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
