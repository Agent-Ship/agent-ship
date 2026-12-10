"""Prometheus ``GET /metrics`` endpoint tests for KEDA worker scaling (issue #109)."""

from __future__ import annotations

import json

from agentship.auth import ApiKeyAuthProvider, EnvApiKeyStore
from agentship.runtime import build_agent
from agentship.spec import AgentSpec
from agentship_service import AgentRegistry, create_app
from fastapi.testclient import TestClient

_KEYS = json.dumps([{"key": "dev", "user": "u1", "tenant": "acme", "scopes": ["*"]}])


def _app_and_client():
    agents = AgentRegistry([build_agent(AgentSpec(name="hello", engine="echo"))])
    auth = ApiKeyAuthProvider(EnvApiKeyStore(raw=_KEYS))
    app = create_app(auth=auth, agents=agents)
    return app, TestClient(app)


def test_metrics_tracks_pending_tasks_and_is_public() -> None:
    """``GET /metrics`` needs no auth and reflects live ``/v1/tasks`` pending counts."""
    _app, client = _app_and_client()

    before = client.get("/metrics")
    assert before.status_code == 200
    assert "text/plain" in before.headers["content-type"]
    assert "agentship_tasks_pending 0\n" in before.text
    assert "agentship_agents_loaded 1\n" in before.text

    created = client.post(
        "/v1/tasks",
        headers={"Authorization": "Bearer dev"},
        json={"agent": "hello", "input": "work"},
    )
    assert created.status_code == 202
    task_id = created.json()["id"]

    queued = client.get("/metrics")
    assert "agentship_tasks_pending 1\n" in queued.text

    cancelled = client.post(
        f"/v1/tasks/{task_id}:cancel",
        headers={"Authorization": "Bearer dev"},
    )
    assert cancelled.status_code == 200

    after = client.get("/metrics")
    assert "agentship_tasks_pending 0\n" in after.text


def test_metrics_supports_async_task_store_and_fails_open() -> None:
    """Supports async ``status_counts()`` (for PostgresTaskStore) and fails open on errors."""

    class _AsyncStore:
        async def status_counts(self) -> dict[str, int]:
            return {"queued": 3, "running": 2}

    class _BrokenStore:
        async def status_counts(self) -> dict[str, int]:
            raise RuntimeError("db unavailable")

    app, client = _app_and_client()
    app.state.tasks = _AsyncStore()
    ok = client.get("/metrics")
    assert ok.status_code == 200
    assert "agentship_tasks_pending 3\n" in ok.text
    assert "agentship_tasks_running 2\n" in ok.text
    assert "agentship_metrics_scrape_errors_total 0\n" in ok.text

    app.state.tasks = _BrokenStore()
    degraded = client.get("/metrics")
    assert degraded.status_code == 200
    assert "agentship_metrics_scrape_errors_total 1\n" in degraded.text
