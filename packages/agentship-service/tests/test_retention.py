"""Retention against a real Postgres: what ``prune`` deletes, and everything it must not.

The tables are shared with other tests, so each test plants rows under fresh ids and asserts on
those rows; the counts are lower bounds.
"""

from __future__ import annotations

import uuid

import pytest
from agentship.context import Caller
from agentship_service.background import PostgresTaskStore, TaskRecord
from agentship_service.retention import prune


async def _sql(uri: str, query: str, params: tuple = ()) -> list:
    from psycopg import AsyncConnection

    async with await AsyncConnection.connect(uri, autocommit=True) as conn:
        cur = await conn.execute(query, params)
        return await cur.fetchall() if cur.description else []


@pytest.fixture
async def planted(postgres_uri):
    """Old and recent tasks, checkpoints and ledger rows; returns their ids by role."""
    store = PostgresTaskStore(postgres_uri)
    ids = {name: uuid.uuid4().hex for name in ("s1", "s2", "s3", "done", "pending", "fresh")}

    async def task(status: str, days_ago: float, session: str) -> str:
        record = TaskRecord.new(Caller(user_id="u", tenant_id="retention"), "r", "x", session)
        await store.create(record)
        await _sql(
            postgres_uri,
            "UPDATE agent_tasks SET status = %s, "
            "updated_at = clock_timestamp() - make_interval(days => %s) WHERE id = %s",
            (status, days_ago, record.id),
        )
        return record.id

    ids["old"] = await task("completed", 40, ids["s1"])
    ids["old_shared"] = await task("cancelled", 40, ids["s2"])
    ids["recent"] = await task("completed", 1, ids["s2"])
    ids["stopped"] = await task("stopped", 40, ids["s3"])
    for session in ("s1", "s2", "s3"):
        await _sql(
            postgres_uri,
            "INSERT INTO checkpoints (thread_id, checkpoint_id, checkpoint) VALUES (%s, 'c', '{}')",
            (ids[session],),
        )
    for key, status, days in (
        ("done", "done", 40),
        ("pending", "pending", 40),
        ("fresh", "done", 1),
    ):
        await _sql(
            postgres_uri,
            "INSERT INTO tool_idempotency_keys (key, status, updated_at) "
            "VALUES (%s, %s, now() - make_interval(days => %s))",
            (ids[key], status, days),
        )
    yield ids
    await store.aclose()


async def _left(uri: str, ids: dict) -> set[str]:
    """Which planted rows still exist, by role."""
    tasks = {r[0] for r in await _sql(uri, "SELECT id FROM agent_tasks")}
    threads = {r[0] for r in await _sql(uri, "SELECT thread_id FROM checkpoints")}
    keys = {r[0] for r in await _sql(uri, "SELECT key FROM tool_idempotency_keys")}
    return {name for name, value in ids.items() if value in tasks | threads | keys}


async def test_a_dry_run_counts_and_deletes_nothing(postgres_uri, planted) -> None:
    pruned = await prune(postgres_uri, 30)
    assert pruned.tasks >= 2 and pruned.sessions >= 1 and pruned.ledger_rows >= 1
    assert await _left(postgres_uri, planted) == set(planted)


async def test_prune_deletes_only_what_nothing_can_need(postgres_uri, planted) -> None:
    pruned = await prune(postgres_uri, 30, apply=True)
    assert pruned.tasks >= 2 and pruned.sessions >= 1 and pruned.ledger_rows >= 1
    assert await _left(postgres_uri, planted) == {
        "recent",  # finished one day ago: inside the window
        "stopped",  # resumable: never pruned, however old
        "s2",  # its old task went, but a kept task still uses the session
        "s3",  # the stopped task's checkpoints
        "pending",  # an unconfirmed side effect stays until an operator resolves it
        "fresh",
    }
