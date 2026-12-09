"""Background tasks over HTTP: ``/v1/tasks`` started, stopped, resumed and cancelled.

The agent (``long_agent.py``) runs three slow steps. Each test holds a step open with ``GATE``,
does something to the task mid-run over the API — ``:stop``, ``:resume``, ``:cancel`` — and then
counts which steps actually ran. The property every test checks is the one a long-running agent
exists for: work that finished before the interruption is never done again.
"""

from __future__ import annotations

import json
import time
import uuid

import agentship_langgraph.models as models
import long_agent
import pytest
from agentship.auth import ApiKeyAuthProvider, EnvApiKeyStore
from agentship.runtime import build_agent
from agentship.spec import AgentSpec
from agentship_service import AgentRegistry, create_app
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


def _events(client: TestClient, task_id: str, key: str = "acme", on_first=None) -> list[dict]:
    """Read a task's ``:events`` stream to its end; ``on_first`` runs after the first event."""
    client.app.state.task_event_interval = 0.02
    events: list[dict] = []
    with client.stream("GET", f"/v1/tasks/{task_id}:events", headers={"x-api-key": key}) as resp:
        assert resp.status_code == 200, resp.read()
        for line in resp.iter_lines():
            if line.startswith("data:"):
                events.append(json.loads(line[len("data:") :]))
                if len(events) == 1 and on_first is not None:
                    on_first()
    return events


def test_events_stream_a_running_task_until_it_completes() -> None:
    """One event per visible change, ending with the outcome — no polling, no repeated frames."""
    long_agent.GATE.clear()
    with _client() as client:
        task_id = _create(client)
        _wait(lambda: long_agent.FIRINGS == [1], "step 1 to start")
        events = _events(client, task_id, on_first=long_agent.GATE.set)
    statuses = [e["status"] for e in events]
    assert statuses[0] == "running" and statuses[-1] == "completed", statuses
    assert events[-1]["result"] == "final: step 1 done | step 2 done | step 3 done"
    assert all(a != b for a, b in zip(events, events[1:], strict=False)), "a frame was repeated"


def test_events_follow_a_stop_and_end_when_the_task_is_stopped() -> None:
    """The stop reaches the stream and the stream ends at ``stopped``.

    ``stopping`` may be coalesced away: a state that lasts less than one read is not replayed.
    """
    long_agent.GATE.clear()
    with _client() as client:
        task_id = _create(client)
        _wait(lambda: long_agent.FIRINGS == [1], "step 1 to start")

        def stop() -> None:
            client.post(f"/v1/tasks/{task_id}:stop", headers={"x-api-key": "acme"})
            long_agent.GATE.set()

        statuses = [e["status"] for e in _events(client, task_id, on_first=stop)]
    assert statuses[0] == "running" and statuses[-1] == "stopped", statuses
    assert set(statuses) <= {"running", "stopping", "stopped"}, statuses


def test_a_settled_task_streams_one_event_and_another_tenant_none() -> None:
    """A finished task yields its final state and closes; another tenant gets a 404."""
    with _client() as client:
        task_id = _create(client, agent="echo")
        _until(client, task_id, "completed")
        assert [e["status"] for e in _events(client, task_id)] == ["completed"]
        resp = client.get(f"/v1/tasks/{task_id}:events", headers={"x-api-key": "beta"})
        assert resp.status_code == 404


def test_a_negative_grace_is_rejected() -> None:
    client = _client(run_tasks=False)
    task_id = _create(client)
    resp = client.post(f"/v1/tasks/{task_id}:stop?grace=-1", headers={"x-api-key": "acme"})
    assert resp.status_code == 422
