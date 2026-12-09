"""The task worker: a long run that is stopped, drained, or recovered after a lost worker.

The agent (``long_agent.py``) runs three slow steps. Each test holds a step open with ``GATE``,
does something to the worker mid-run — stops it, shuts it down, lets its lease lapse —
and then counts which steps actually ran. The property every test checks is the one a
long-running agent exists for: work that finished before the interruption is never done again.
"""

from __future__ import annotations

import asyncio
import time

import agentship_langgraph.models as models
import long_agent
import pytest
from agentship.context import Caller
from agentship.runtime import build_agent
from agentship.spec import AgentSpec
from agentship_service import AgentRegistry
from agentship_service.background import (
    InMemoryTaskStore,
    TaskRecord,
    TaskWorker,
)

_FAST = {"poll_interval": 0.02, "lease_seconds": 3.0}


@pytest.fixture(autouse=True)
def _scripted_model(monkeypatch):
    """Every langgraph agent here is driven by the scripted step model; steps start released."""
    monkeypatch.setattr(models, "resolve_model", lambda *a, **k: long_agent.StepModel())
    long_agent.FIRINGS.clear()
    long_agent.GATE.set()
    yield
    long_agent.GATE.set()


def _agents() -> AgentRegistry:
    return AgentRegistry(
        [
            build_agent(long_agent.spec("worker")),
            build_agent(AgentSpec(name="echo", engine="echo")),
        ]
    )


def _wait(predicate, what: str, timeout: float = 15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    pytest.fail(f"timed out waiting for {what}")


async def _settled(store, task_id: str, *, leaving: str | None = None, reaching: str | None = None):
    for _ in range(750):
        row = await store.get(task_id)
        if (reaching and row.status == reaching) or (leaving and row.status != leaving):
            return row
        await asyncio.sleep(0.02)
    pytest.fail(f"task {task_id} never settled")


async def test_a_worker_runs_a_pending_task_to_completion() -> None:
    store = InMemoryTaskStore()
    record = TaskRecord.new(Caller(user_id="u", tenant_id="t"), "worker", "go", None)
    await store.create(record)
    worker = TaskWorker(store, _agents(), **_FAST)
    await worker.start()
    row = await _settled(store, record.id, reaching="completed")
    await worker.aclose()
    assert row.result == "final: step 1 done | step 2 done | step 3 done"
    assert (row.attempts, row.worker_id, row.resume_token["engine"]) == (1, None, "langgraph")
    assert long_agent.FIRINGS == [1, 2, 3]


async def test_a_stop_reaches_the_running_turn_and_it_stops_after_its_step() -> None:
    """``notify_stop`` (or the heartbeat) drains the turn; the row ends ``stopped``, resumable."""
    store = InMemoryTaskStore()
    record = TaskRecord.new(Caller(user_id="u", tenant_id="t"), "worker", "go", None)
    await store.create(record)
    long_agent.GATE.clear()
    worker = TaskWorker(store, _agents(), **_FAST)
    await worker.start()
    while long_agent.FIRINGS != [1]:
        await asyncio.sleep(0.01)
    await store.request_stop(record.id)
    worker.notify_stop(record.id)
    long_agent.GATE.set()
    row = await _settled(store, record.id, reaching="stopped")
    assert long_agent.FIRINGS == [1]
    await store.request_resume(record.id)
    worker.wake()
    row = await _settled(store, record.id, reaching="completed")
    await worker.aclose()
    assert (row.attempts, long_agent.FIRINGS) == (2, [1, 2, 3])


async def test_worker_shutdown_drains_and_requeues_for_the_next_worker() -> None:
    """SIGTERM path: a closing worker stops at the step boundary and puts the task back.

    A rolling deploy must neither lose a run nor restart it: the next worker resumes it.
    """
    store = InMemoryTaskStore()
    agents = _agents()
    record = TaskRecord.new(Caller(user_id="u", tenant_id="t"), "worker", "go", None)
    await store.create(record)
    long_agent.GATE.clear()
    first = TaskWorker(store, agents, **_FAST)
    await first.start()
    while long_agent.FIRINGS != [1]:
        await asyncio.sleep(0.01)
    closing = asyncio.create_task(first.aclose())
    await asyncio.sleep(0.05)
    long_agent.GATE.set()
    await closing
    requeued = await store.get(record.id)
    assert (requeued.status, requeued.mode) == ("pending", "resume")
    assert long_agent.FIRINGS == [1]

    second = TaskWorker(store, agents, **_FAST)
    await second.start()
    while (await store.get(record.id)).status != "completed":
        await asyncio.sleep(0.02)
    await second.aclose()
    assert long_agent.FIRINGS == [1, 2, 3]


async def test_a_task_whose_worker_died_is_recovered_when_its_lease_lapses() -> None:
    """A worker that vanished left a ``running`` row; once its lease lapses another takes it.

    It died before its first checkpoint, so nothing is resumable and the run starts — exactly once.
    """
    store = InMemoryTaskStore()
    record = TaskRecord.new(Caller(user_id="u", tenant_id="t"), "worker", "go", None)
    record.status, record.worker_id, record.attempts = "running", "dead", 1
    record.lease_expires_at = time.time() - 1
    await store.create(record)
    worker = TaskWorker(store, _agents(), **_FAST)
    await worker.start()
    while (row := await store.get(record.id)).status != "completed":
        await asyncio.sleep(0.02)
    await worker.aclose()
    assert row.attempts == 2
    assert long_agent.FIRINGS == [1, 2, 3]


async def test_a_lost_non_durable_run_fails_instead_of_running_twice() -> None:
    """Without checkpoints there is nothing to resume; re-running blind could repeat effects."""
    store = InMemoryTaskStore()
    record = TaskRecord.new(Caller(user_id="u", tenant_id="t"), "echo", "go", None)
    record.status, record.worker_id, record.attempts = "running", "dead", 1
    record.lease_expires_at = time.time() - 1
    await store.create(record)
    worker = TaskWorker(store, _agents(), **_FAST)
    await worker.start()
    while (row := await store.get(record.id)).status == "running":
        await asyncio.sleep(0.02)
    await worker.aclose()
    assert row.status == "failed"
    assert "not durable" in row.error
