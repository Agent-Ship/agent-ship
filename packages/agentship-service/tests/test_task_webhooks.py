"""Task webhooks: a settled task is POSTed, signed, to the operator's URL; it never fails the task.

A real HTTP server on a loopback port stands in for the receiver, so the test reads what crossed
the wire: the body, the event header and the HMAC signature.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from agentship.auth import ApiKeyAuthProvider, EnvApiKeyStore
from agentship.runtime import build_agent
from agentship.spec import AgentSpec
from agentship_service import AgentRegistry, create_app
from agentship_service.webhooks import TaskWebhook, sign
from fastapi.testclient import TestClient

_KEYS = json.dumps([{"key": "acme", "user": "u1", "tenant": "acme", "scopes": ["*"]}])
_SECRET = "s3cret"


@pytest.fixture
def receiver():
    """A loopback endpoint that records each POST and answers with ``receiver.codes`` in turn."""
    calls: list[dict] = []
    codes: list[int] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - the stdlib's name
            body = self.rfile.read(int(self.headers["Content-Length"]))
            calls.append({"body": body, "headers": {k.lower(): v for k, v in self.headers.items()}})
            self.send_response(codes.pop(0) if codes else 204)
            self.end_headers()

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.url = f"http://127.0.0.1:{server.server_port}/hook"
    server.calls, server.codes = calls, codes
    yield server
    server.shutdown()


def _client(url: str, **kwargs) -> TestClient:
    webhook = TaskWebhook(url, secret=_SECRET, attempts=3, backoff=0.01)
    return TestClient(
        create_app(
            auth=ApiKeyAuthProvider(EnvApiKeyStore(raw=_KEYS)),
            agents=AgentRegistry([build_agent(AgentSpec(name="echo", engine="echo"))]),
            task_webhook=webhook,
            task_worker_options={"poll_interval": 0.02},
            **kwargs,
        )
    )


def _wait_for(calls: list, n: int) -> None:
    deadline = time.monotonic() + 10
    while len(calls) < n and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(calls) >= n, f"{len(calls)} webhook call(s), wanted {n}"


def _create(client: TestClient) -> str:
    resp = client.post(
        "/v1/tasks", headers={"x-api-key": "acme"}, json={"agent": "echo", "input": "hi"}
    )
    assert resp.status_code == 202, resp.text
    return resp.json()["id"]


def test_a_completed_task_is_posted_signed_with_its_outcome(receiver) -> None:
    with _client(receiver.url) as client:
        task_id = _create(client)
        _wait_for(receiver.calls, 1)
    call = receiver.calls[0]
    payload = json.loads(call["body"])
    assert payload["event"] == "task.settled"
    assert (payload["task"]["id"], payload["task"]["status"]) == (task_id, "completed")
    assert call["headers"]["x-agentship-event"] == "task.settled"
    assert call["headers"]["x-agentship-signature"] == sign(_SECRET, call["body"])
    assert len(receiver.calls) == 1, "one settlement, one delivery"


def test_a_task_stopped_by_a_request_is_posted_too(receiver) -> None:
    """No worker settles a pending task's ``:stop`` — the route does, and it notifies as well."""
    with _client(receiver.url, run_tasks=False) as client:
        task_id = _create(client)
        client.post(f"/v1/tasks/{task_id}:stop", headers={"x-api-key": "acme"})
        _wait_for(receiver.calls, 1)
    assert json.loads(receiver.calls[0]["body"])["task"]["status"] == "stopped"


def test_a_failing_receiver_is_retried_and_never_fails_the_task(receiver) -> None:
    receiver.codes.extend([500, 503, 500])
    with _client(receiver.url) as client:
        task_id = _create(client)
        _wait_for(receiver.calls, 3)
        status = client.get(f"/v1/tasks/{task_id}", headers={"x-api-key": "acme"}).json()
    assert status["status"] == "completed"
    assert len(receiver.calls) == 3, "delivery was not given up after `attempts` tries"


def test_the_webhook_is_off_unless_configured(monkeypatch) -> None:
    monkeypatch.delenv("AGENTSHIP_TASK_WEBHOOK_URL", raising=False)
    assert TaskWebhook.from_env() is None
    monkeypatch.setenv("AGENTSHIP_TASK_WEBHOOK_URL", "https://hooks.example/agentship")
    monkeypatch.setenv("AGENTSHIP_TASK_WEBHOOK_SECRET", _SECRET)
    hook = TaskWebhook.from_env()
    assert (hook.url, hook.secret) == ("https://hooks.example/agentship", _SECRET)
