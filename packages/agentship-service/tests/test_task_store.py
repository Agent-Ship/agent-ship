"""The :class:`TaskStore` contract — every lifecycle transition, against every store.

Each transition is conditional, so two writers racing on one task cannot both win: a second
claim gets nothing, only the lease holder can renew or finish, and a stop or resume of a task in
the wrong state returns ``None`` instead of rewriting it. The ``store`` fixture is parametrized so
a store that joins the contract runs the same assertions.
"""

from __future__ import annotations

import time
import uuid

import pytest
from agentship.context import Caller
from agentship_service.background import (
    InMemoryTaskStore,
    PostgresTaskStore,
    TaskRecord,
    open_task_store,
)


@pytest.fixture(params=["memory", "postgres"])
def store_uri(request) -> str | None:
    """``None`` for the in-memory store; the migrated test database (or a skip) for Postgres."""
    return None if request.param == "memory" else request.getfixturevalue("postgres_uri")


@pytest.fixture
async def store(store_uri):
    """Each store under the same contract."""
    s = open_task_store(store_uri)
    yield s
    if isinstance(s, PostgresTaskStore):
        await s.aclose()


def _record(tenant: str | None = None) -> TaskRecord:
    caller = Caller(user_id="u", tenant_id=tenant or uuid.uuid4().hex, scopes=frozenset({"*"}))
    # No served agent has this name, so a worker sharing the test table fails it at once
    # rather than running it.
    return TaskRecord.new(caller, "store-contract", "go", None)


async def _claim_this(store, record: TaskRecord, worker: str = "w1", lease: float = 30):
    """Claim until ``record`` comes back — other tests' rows may share a real table."""
    for _ in range(50):
        claimed = await store.claim(worker, lease)
        if claimed is None or claimed.id == record.id:
            return claimed
        await store.finish(claimed.id, worker, status="completed")
    return None


async def test_a_new_task_is_pending_with_its_own_session_and_owner() -> None:
    record = _record("acme")
    assert (record.status, record.mode, record.tenant_id) == ("pending", "run", "acme")
    assert record.session_id, "without a session the task could be stopped but never resumed"
    assert record.caller().scopes == frozenset({"*"})


async def test_claim_takes_a_pending_task_once_and_holds_it_under_a_lease(store) -> None:
    record = _record()
    await store.create(record)
    claimed = await _claim_this(store, record)
    assert (claimed.status, claimed.worker_id, claimed.attempts) == ("running", "w1", 1)
    assert claimed.lease_expires_at > time.time()
    again = await store.claim("w2", 30)
    assert again is None or again.id != record.id, "one task was claimed by two workers"


async def test_a_lapsed_lease_is_reclaimed_in_resume_mode(store) -> None:
    """Its worker died mid-turn: the next claim continues the checkpoint, never restarts."""
    record = _record()
    await store.create(record)
    await _claim_this(store, record, "dead", lease=0.05)
    time.sleep(0.1)
    claimed = await _claim_this(store, record, "w2")
    assert (claimed.mode, claimed.worker_id, claimed.attempts) == ("resume", "w2", 2)


async def test_only_the_lease_holder_can_renew_or_finish(store) -> None:
    record = _record()
    await store.create(record)
    await _claim_this(store, record)
    assert await store.heartbeat(record.id, "w1", 30) is False
    assert await store.heartbeat(record.id, "intruder", 30) is None
    assert await store.finish(record.id, "intruder", status="completed") is None
    done = await store.finish(record.id, "w1", status="completed", result={"answer": 42})
    assert (done.status, done.worker_id, done.result) == ("completed", None, {"answer": 42})


async def test_stop_settles_a_pending_task_and_flags_a_running_one(store) -> None:
    pending, running = _record(), _record()
    for r in (pending, running):
        await store.create(r)
    assert (await store.request_stop(pending.id)).status == "stopped"
    await _claim_this(store, running)
    flagged = await store.request_stop(running.id)
    assert (flagged.status, flagged.stop_requested) == ("stopping", True)
    assert await store.heartbeat(running.id, "w1", 30) is True, "the worker never hears the stop"


async def test_cancel_of_a_pending_task_is_final(store) -> None:
    record = _record()
    await store.create(record)
    assert (await store.request_stop(record.id, cancel=True)).status == "cancelled"
    assert await store.request_resume(record.id) is None


async def test_a_stopping_task_whose_worker_died_is_settled_as_stopped(store) -> None:
    """The user asked for a stop; the checkpoint is where it got to — do not run it again."""
    record = _record()
    await store.create(record)
    await _claim_this(store, record, "dead", lease=0.05)
    await store.request_stop(record.id)
    time.sleep(0.1)
    await store.claim("w2", 30)
    settled = await store.get(record.id)
    assert (settled.status, settled.worker_id) == ("stopped", None)


async def test_resume_requeues_only_a_resumable_task(store) -> None:
    record = _record()
    await store.create(record)
    assert await store.request_resume(record.id) is None, "a pending task is not resumable"
    await _claim_this(store, record)
    await store.finish(record.id, "w1", status="paused", interrupt={"q": "approve?"})
    queued = await store.request_resume(record.id, {"approved": True})
    assert (queued.status, queued.mode, queued.resume_value) == (
        "pending",
        "resume",
        {"approved": True},
    )
    assert queued.interrupt is None


async def test_a_finished_task_can_be_neither_stopped_nor_cancelled(store) -> None:
    record = _record()
    await store.create(record)
    await _claim_this(store, record)
    await store.finish(record.id, "w1", status="completed")
    assert await store.request_stop(record.id) is None
    assert await store.cancel_idle(record.id) is None


async def test_cancel_idle_ends_a_stopped_task(store) -> None:
    record = _record()
    await store.create(record)
    await store.request_stop(record.id)
    assert (await store.cancel_idle(record.id)).status == "cancelled"


async def test_a_tenant_lists_only_its_own_tasks(store) -> None:
    tenant = uuid.uuid4().hex
    mine, other = _record(tenant), _record()
    for r in (mine, other):
        await store.create(r)
    assert [r.id for r in await store.for_tenant(tenant)] == [mine.id]
    assert await store.get("no-such-task") is None


async def test_the_in_memory_store_hands_out_copies() -> None:
    """A caller mutating the record it got back cannot change the stored task."""
    store = InMemoryTaskStore()
    record = _record()
    await store.create(record)
    record.status = "completed"
    fetched = await store.get(record.id)
    fetched.status = "failed"
    assert (await store.get(record.id)).status == "pending"


def test_the_store_follows_the_checkpointer_uri() -> None:
    """Task rows and the checkpoints they resume from can never live in different places."""
    assert isinstance(open_task_store(None), InMemoryTaskStore)
    assert isinstance(open_task_store("postgresql://x@localhost/db"), PostgresTaskStore)


async def test_postgres_rows_round_trip_json_and_timestamps(postgres_uri) -> None:
    """Outcomes are ``jsonb`` and times are epoch floats, as the wire model expects them."""
    pg = PostgresTaskStore(postgres_uri)
    try:
        record = _record()
        await pg.create(record)
        await _claim_this(pg, record)
        done = await pg.finish(
            record.id, "w1", status="completed", result={"n": [1, 2]}, resume_token={"t": 1}
        )
        assert (done.result, done.resume_token, done.scopes) == ({"n": [1, 2]}, {"t": 1}, ["*"])
        assert done.updated_at >= done.created_at > 0
        assert await pg.request_resume(record.id) is None, "a completed task was resumable"
    finally:
        await pg.aclose()


async def test_a_stop_with_grace_sets_a_deadline_that_only_shortens_and_resume_clears(store):
    """``:stop?grace=`` records when to force; a second, longer grace never pushes it back."""
    record = _record()
    await store.create(record)
    await _claim_this(store, record)
    assert (await store.request_stop(record.id)).stop_deadline is None
    before = time.time()
    graced = await store.request_stop(record.id, grace=30)
    assert before + 29 < graced.stop_deadline < time.time() + 31
    later = await store.request_stop(record.id, grace=300)
    assert later.stop_deadline == pytest.approx(graced.stop_deadline)
    await store.finish(record.id, "w1", status="stopped", stop_requested=False, stop_deadline=None)
    assert (await store.request_resume(record.id)).stop_deadline is None
