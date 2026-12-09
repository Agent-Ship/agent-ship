"""Retention: delete what finished background tasks leave behind, once nothing can need it.

Every task keeps a row in ``agent_tasks`` and, through its session, a LangGraph checkpoint
thread; side-effecting tools add rows to the idempotency ledger. None of it expires on its own.
:func:`prune` (``agentship db prune``) deletes, in one transaction:

* **task rows** that ended for good — ``completed`` or ``cancelled`` — longer ago than the cutoff.
  A ``stopped``, ``paused`` or ``failed`` task can still be resumed, so it is never pruned;
* **checkpoints** (``checkpoints``, ``checkpoint_writes``, ``checkpoint_blobs``) of those tasks'
  sessions, unless a task that is kept still uses the same session;
* **ledger rows** that settled (``done``) longer ago than the cutoff. A ``pending`` row means a
  crash left a side effect unconfirmed; it stays until an operator resolves it.

Without ``apply`` the same deletes run and are rolled back, so the counts are exact.
"""

from __future__ import annotations

from dataclasses import dataclass

from agentship.primitives.ledger import LEDGER_TABLE

from .background import TASKS_TABLE, TERMINAL

#: LangGraph's checkpoint tables, all keyed by ``thread_id`` (the task's ``session_id``).
CHECKPOINT_TABLES = ("checkpoint_writes", "checkpoint_blobs", "checkpoints")


@dataclass(frozen=True)
class Pruned:
    """What one :func:`prune` deleted (or, without ``apply``, would delete)."""

    tasks: int
    sessions: int
    ledger_rows: int


async def prune(conninfo: str, older_than_days: float, *, apply: bool = False) -> Pruned:
    """Delete finished tasks older than ``older_than_days``, their checkpoints, old ledger rows."""
    from psycopg import AsyncConnection

    cutoff = "clock_timestamp() - make_interval(secs => %s)"
    seconds = older_than_days * 86400
    async with await AsyncConnection.connect(conninfo) as conn, conn.cursor() as cur:
        await cur.execute(
            f"DELETE FROM {TASKS_TABLE} WHERE status = ANY(%s) AND updated_at < {cutoff} "
            "RETURNING session_id",
            (sorted(TERMINAL), seconds),
        )
        rows = await cur.fetchall()
        sessions = sorted({session for (session,) in rows})
        await cur.execute(
            f"SELECT DISTINCT session_id FROM {TASKS_TABLE} WHERE session_id = ANY(%s)",
            (sessions,),
        )
        kept = {session for (session,) in await cur.fetchall()}
        orphans = [s for s in sessions if s not in kept]
        threads: set[str] = set()
        if orphans and await _exists(cur, "checkpoints"):
            for table in CHECKPOINT_TABLES:
                await cur.execute(
                    f"DELETE FROM {table} WHERE thread_id = ANY(%s) RETURNING thread_id",
                    (orphans,),
                )
                threads.update(thread for (thread,) in await cur.fetchall())
        ledger_rows = 0
        if await _exists(cur, LEDGER_TABLE):
            await cur.execute(
                f"DELETE FROM {LEDGER_TABLE} WHERE status = 'done' AND updated_at < {cutoff}",
                (seconds,),
            )
            ledger_rows = cur.rowcount
        if apply:
            await conn.commit()
        else:
            await conn.rollback()
    return Pruned(tasks=len(rows), sessions=len(threads), ledger_rows=ledger_rows)


async def _exists(cur, table: str) -> bool:
    await cur.execute("SELECT to_regclass(%s) IS NOT NULL", (table,))
    return bool((await cur.fetchone())[0])
