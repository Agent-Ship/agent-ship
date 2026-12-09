"""The task worker: a long run that is stopped, drained, recovered after a lost worker, or killed.

The agent (``long_agent.py``) runs three slow steps. Each test holds a step open with ``GATE``,
does something to the worker mid-run — stops it, shuts it down, lets its lease lapse, kills its
process — and then counts which steps actually ran. The property every test checks is the one a
long-running agent exists for: work that finished before the interruption is never done again.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import agentship_langgraph.models as models
import long_agent
import pytest
from agentship.context import Caller
from agentship.runtime import build_agent
from agentship.spec import AgentSpec
from agentship_service import AgentRegistry
from agentship_service.background import (
    InMemoryTaskStore,
    PostgresTaskStore,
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


async def _force_stop(*, through_heartbeat: bool) -> None:
    """Stop with a short grace while step 1 never ends; then resume with the gate open."""
    store = InMemoryTaskStore()
    record = TaskRecord.new(Caller(user_id="u", tenant_id="t"), "worker", "go", None)
    await store.create(record)
    long_agent.GATE.clear()
    worker = TaskWorker(store, _agents(), poll_interval=0.02, lease_seconds=0.3)
    await worker.start()
    while long_agent.FIRINGS != [1]:
        await asyncio.sleep(0.01)
    await store.request_stop(record.id, grace=0.2)
    if not through_heartbeat:
        worker.notify_stop(record.id, grace=0.2)
    row = await _settled(store, record.id, reaching="stopped")
    assert "force-stopped" in row.error
    assert long_agent.FIRINGS == [1]
    long_agent.GATE.set()
    await store.request_resume(record.id)
    worker.wake()
    row = await _settled(store, record.id, reaching="completed")
    await worker.aclose()
    assert long_agent.FIRINGS == [1, 1, 2, 3], "the cut-off step was not run again on resume"


async def test_a_stop_with_grace_cuts_off_a_step_that_never_ends() -> None:
    """The step in flight is cancelled at the deadline; resume runs it again from the checkpoint."""
    await _force_stop(through_heartbeat=False)


async def test_a_graced_stop_from_another_replica_is_forced_through_the_heartbeat() -> None:
    """No ``notify_stop``: the worker reads the deadline from the row, as a remote one would."""
    await _force_stop(through_heartbeat=True)


# --- Postgres: a real crash, recovered by a new process ---------------------------------------


def test_sigkilled_worker_is_recovered_by_a_new_process_from_its_checkpoint(
    postgres_uri, tmp_path
) -> None:
    """Kill -9 a worker process mid-step 2; a NEW worker process finishes the task.

    Step 1 had finished and been checkpointed, so it must not run again. Step 2 was mid-flight
    — it is re-run, which is why a step with a side effect goes through the idempotency ledger.
    """
    store = PostgresTaskStore(postgres_uri)
    record = TaskRecord.new(
        Caller(user_id="u", tenant_id=uuid.uuid4().hex), "worker", "go", uuid.uuid4().hex
    )
    asyncio.run(store.create(record))
    here = Path(__file__).parent
    env = {
        **os.environ,
        "AGENT_SESSION_STORE_URI": postgres_uri,
        "LONG_DIR": str(tmp_path),
        "LONG_TASK": record.id,
        "LONG_LEASE": "1.5",
        "PYTHONPATH": os.pathsep.join([str(here), *sys.path]),
    }
    first = subprocess.Popen(  # noqa: S603 — our interpreter, our script
        [sys.executable, str(here / "long_agent.py")],
        env={**env, "LONG_HANG_AT": "2"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait(lambda: (tmp_path / "ready").exists() or first.poll() is not None, "step 2", 60)
        assert first.poll() is None, first.stderr.read()
    finally:
        first.send_signal(signal.SIGKILL)
        first.wait(timeout=30)
    assert first.returncode == -signal.SIGKILL

    second = subprocess.run(  # noqa: S603
        [sys.executable, str(here / "long_agent.py")],
        env={**env, "LONG_HANG_AT": "0"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert second.returncode == 0, second.stderr
    outcome = json.loads(second.stdout.strip().splitlines()[-1])
    assert outcome["status"] == "completed", outcome
    assert outcome["result"] == "final: step 1 done | step 2 done | step 3 done"
    firings = (tmp_path / "firings").read_text().split()
    assert firings == ["1", "2", "2", "3"], "a checkpointed step ran again"
    row = asyncio.run(store.get(record.id))
    assert row.attempts == 2
