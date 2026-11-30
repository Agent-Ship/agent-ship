"""Background tasks end to end: a long run that is stopped, resumed, drained and recovered.

The agent (``long_agent.py``) runs three slow steps. Each test holds a step open with ``GATE``,
does something to the task mid-run — ``:stop``, a worker shutdown, a lapsed lease — and then
counts which steps actually ran. The property every test checks is the one a long-running agent
exists for: work that finished before the interruption is never done again.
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
from agentship.auth import ApiKeyAuthProvider, EnvApiKeyStore
from agentship.context import Caller
from agentship.errors import RunStopped
from agentship.runtime import build_agent
from agentship.spec import AgentSpec
from agentship.stop import StopSignal, current_stop
from agentship_service import AgentRegistry, create_app
from agentship_service.background import (
    InMemoryTaskStore,
    PostgresTaskStore,
    TaskRecord,
    TaskWorker,
)
from fastapi.testclient import TestClient

_KEYS = json.dumps(
    [
        {"key": "acme", "user": "u1", "tenant": "acme", "scopes": ["*"]},
        {"key": "beta", "user": "u2", "tenant": "beta", "scopes": ["*"]},
    ]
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


def _client(**kwargs) -> TestClient:
    auth = ApiKeyAuthProvider(EnvApiKeyStore(raw=_KEYS))
    return TestClient(create_app(auth=auth, agents=_agents(), task_worker_options=_FAST, **kwargs))


def _wait(predicate, what: str, timeout: float = 15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    pytest.fail(f"timed out waiting for {what}")


def _status(client: TestClient, task_id: str, key: str = "acme") -> dict:
    return client.get(f"/v1/tasks/{task_id}", headers={"x-api-key": key}).json()


def _until(client: TestClient, task_id: str, status: str) -> dict:
    def reached() -> dict | None:
        body = _status(client, task_id)
        return body if body["status"] == status else None

    return _wait(reached, f"task {task_id} to become {status}")


def _create(client: TestClient, agent: str = "worker", key: str = "acme") -> str:
    resp = client.post(
        "/v1/tasks",
        headers={"x-api-key": key},
        json={"agent": agent, "input": "do the steps", "session_id": uuid.uuid4().hex},
    )
    assert resp.status_code == 202, resp.text
    return resp.json()["id"]


def test_a_task_runs_in_the_background_to_completion() -> None:
    """``POST`` returns at once; the run finishes without anyone holding a request open."""
    with _client() as client:
        task_id = _create(client)
        body = _until(client, task_id, "completed")
    assert body["result"] == "final: step 1 done | step 2 done | step 3 done"
    assert body["attempts"] == 1
    assert body["resume_token"]["engine"] == "langgraph"
    assert long_agent.FIRINGS == [1, 2, 3]


def test_stop_mid_run_then_resume_continues_without_redoing_finished_steps() -> None:
    """The headline: stop during step 1, resume, and steps 2–3 run — step 1 never runs again."""
    long_agent.GATE.clear()
    with _client() as client:
        task_id = _create(client)
        _wait(lambda: long_agent.FIRINGS == [1], "step 1 to start")

        stopping = client.post(f"/v1/tasks/{task_id}:stop", headers={"x-api-key": "acme"})
        assert stopping.status_code == 200
        assert stopping.json()["status"] == "stopping"

        long_agent.GATE.set()  # step 1 finishes; the run stops at the boundary after it
        stopped = _until(client, task_id, "stopped")
        assert stopped["result"] is None
        time.sleep(0.2)
        assert long_agent.FIRINGS == [1], "a stopped run went on to the next step"

        resumed = client.post(f"/v1/tasks/{task_id}:resume", headers={"x-api-key": "acme"})
        assert resumed.status_code == 202
        body = _until(client, task_id, "completed")

    assert long_agent.FIRINGS == [1, 2, 3]
    assert body["result"] == "final: step 1 done | step 2 done | step 3 done"
    assert body["attempts"] == 2


def test_another_tenant_cannot_stop_or_resume_a_task() -> None:
    """Writes to another tenant's task are refused (403), like ``:cancel``."""
    with TestClient(
        create_app(auth=ApiKeyAuthProvider(EnvApiKeyStore(raw=_KEYS)), agents=_agents())
    ) as client:
        long_agent.GATE.clear()
        task_id = _create(client)
        for verb in ("stop", "resume"):
            resp = client.post(f"/v1/tasks/{task_id}:{verb}", headers={"x-api-key": "beta"})
            assert resp.status_code == 403, verb
        long_agent.GATE.set()


def test_a_pending_task_stops_at_once_and_resume_requeues_it() -> None:
    """With no worker running, ``:stop`` settles a pending task and ``:resume`` puts it back."""
    client = _client(run_tasks=False)
    task_id = _create(client)
    assert (
        client.post(f"/v1/tasks/{task_id}:stop", headers={"x-api-key": "acme"}).json()["status"]
        == "stopped"
    )
    again = client.post(f"/v1/tasks/{task_id}:resume", headers={"x-api-key": "acme"})
    assert again.status_code == 202 and again.json()["status"] == "pending"


def test_resume_is_refused_for_an_agent_that_is_not_durable() -> None:
    """No checkpoint to continue from → 400, never a silent restart from the top."""
    client = _client(run_tasks=False)
    task_id = _create(client, agent="echo")
    client.post(f"/v1/tasks/{task_id}:stop", headers={"x-api-key": "acme"})
    resp = client.post(f"/v1/tasks/{task_id}:resume", headers={"x-api-key": "acme"})
    assert resp.status_code == 400
    assert resp.json()["code"] == "unsupported"


def test_a_finished_task_cannot_be_stopped_or_cancelled() -> None:
    """Stopping or cancelling a completed task is a 409, not a silent rewrite of its outcome."""
    with _client() as client:
        task_id = _create(client, agent="echo")
        _until(client, task_id, "completed")
        for verb in ("stop", "cancel"):
            resp = client.post(f"/v1/tasks/{task_id}:{verb}", headers={"x-api-key": "acme"})
            assert resp.status_code == 409, verb


def test_cancel_of_a_running_task_stops_it_for_good() -> None:
    """``:cancel`` mid-run drains like ``:stop`` but ends ``cancelled``, and cannot be resumed."""
    long_agent.GATE.clear()
    with _client() as client:
        task_id = _create(client)
        _wait(lambda: long_agent.FIRINGS == [1], "step 1 to start")
        assert (
            client.post(f"/v1/tasks/{task_id}:cancel", headers={"x-api-key": "acme"}).json()[
                "status"
            ]
            == "stopping"
        )
        long_agent.GATE.set()
        _until(client, task_id, "cancelled")
        resp = client.post(f"/v1/tasks/{task_id}:resume", headers={"x-api-key": "acme"})
        assert resp.status_code == 409


async def test_the_engine_stops_at_a_step_boundary_and_resumes_by_session() -> None:
    """Below HTTP: a requested :class:`StopSignal` makes ``agent.run`` raise ``RunStopped``."""
    agent = build_agent(long_agent.spec())
    caller = Caller(user_id="u", tenant_id="t")
    session = uuid.uuid4().hex
    stop = StopSignal()
    stop.request("stop")
    token = current_stop.set(stop)
    try:
        with pytest.raises(RunStopped):
            await agent.run("go", caller=caller, session_id=session)
    finally:
        current_stop.reset(token)
    assert len(long_agent.FIRINGS) < long_agent.STEPS
    result = await agent.resume(caller=caller, session_id=session)
    assert result.output.startswith("final:")
    assert long_agent.FIRINGS == [1, 2, 3]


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


# --- Postgres: several workers, one table, and a real crash --------------------------------------


async def test_postgres_store_hands_a_task_to_exactly_one_worker(postgres_uri) -> None:
    """``SKIP LOCKED``: two workers polling one table never claim the same row; a stop asked
    through one replica reaches the worker holding the task via its heartbeat."""
    api, worker_a, worker_b = (PostgresTaskStore(postgres_uri) for _ in range(3))
    try:
        record = TaskRecord.new(Caller(user_id="u", tenant_id=uuid.uuid4().hex), "x", "go", None)
        await api.create(record)
        claims = [await s.claim(name, 30) for s, name in ((worker_a, "a"), (worker_b, "b"))]
        mine = [c for c in claims if c is not None and c.id == record.id]
        assert len(mine) == 1 and mine[0].status == "running"
        holder = "a" if claims[0] is not None and claims[0].id == record.id else "b"
        store = worker_a if holder == "a" else worker_b

        assert (await api.request_stop(record.id)).status == "stopping"
        assert await store.heartbeat(record.id, holder, 30) is True
        assert await store.heartbeat(record.id, "someone-else", 30) is None
        done = await store.finish(record.id, holder, status="stopped", result={"k": 1})
        assert (done.status, done.worker_id) == ("stopped", None)
        assert (await api.request_resume(record.id)).mode == "resume"
        assert [r.id for r in await api.for_tenant(record.tenant_id)] == [record.id]
    finally:
        for s in (api, worker_a, worker_b):
            await s.aclose()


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
