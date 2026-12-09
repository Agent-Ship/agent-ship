"""kagent Bring-Your-Own-Agent (BYO) contract tests (issue #109).

Verifies the three invariants required for AgentShip to run inside kagent and on
self-hosted Kubernetes:
1. Public A2A discovery + Agent Card + authenticated JSON-RPC endpoint.
2. Unauthenticated ``GET /readyz`` readiness probe reflecting runtime + ``/data`` state.
3. Writable state directory configured via ``AGENTSHIP_DATA_DIR`` (``/data`` in containers).
"""

from __future__ import annotations

import json
from pathlib import Path

from agentship.auth import ApiKeyAuthProvider, EnvApiKeyStore
from agentship.runtime import build_agent
from agentship.spec import AgentSpec
from agentship_service import AgentRegistry, create_app
from fastapi.testclient import TestClient

_KEYS = json.dumps([{"key": "byo-key", "user": "kagent", "tenant": "default", "scopes": ["*"]}])


def _app_client() -> TestClient:
    """Build a real AgentShip app exposing one echo agent over A2A."""
    agents = AgentRegistry(
        [
            build_agent(
                AgentSpec(
                    name="assistant",
                    engine="echo",
                    prompt="echoes input",
                    a2a={"expose": True, "security": ["apiKey"]},
                )
            )
        ]
    )
    auth = ApiKeyAuthProvider(EnvApiKeyStore(raw=_KEYS))
    return TestClient(create_app(auth=auth, agents=agents))


def test_readyz_is_public_and_validates_data_dir(tmp_path: Path, monkeypatch) -> None:
    """``GET /readyz`` requires no auth, returns 200 when data_dir is writable, 503 otherwise."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("AGENTSHIP_DATA_DIR", str(data_dir))

    client = _app_client()
    res = client.get("/readyz")
    assert res.status_code == 200
    body = res.json()
    assert body == {"status": "ready", "agents": 1, "data_dir": str(data_dir)}

    # Missing directory fails readiness closed with 503 so Kubernetes stops routing traffic.
    monkeypatch.setenv("AGENTSHIP_DATA_DIR", str(tmp_path / "missing"))
    not_ready = client.get("/readyz")
    assert not_ready.status_code == 503
    assert not_ready.json()["status"] == "not_ready"


def test_kagent_byo_a2a_discovery_card_and_rpc(tmp_path: Path, monkeypatch) -> None:
    """A kagent BYO peer can discover the A2A agent, fetch its card, and invoke message/send."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("AGENTSHIP_DATA_DIR", str(data_dir))
    client = _app_client()

    # 1. Public discovery index
    index = client.get("/.well-known/agents.json")
    assert index.status_code == 200
    assert any(a["name"] == "assistant" for a in index.json()["agents"])

    # 2. Public Agent Card
    card = client.get("/a2a/assistant/.well-known/agent-card.json")
    assert card.status_code == 200
    assert card.json()["name"] == "assistant"

    # 3. Authenticated JSON-RPC message/send
    rpc = client.post(
        "/a2a/assistant",
        headers={"Authorization": "Bearer byo-key"},
        json={
            "jsonrpc": "2.0",
            "id": "1",
            "method": "message/send",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [{"kind": "text", "text": "hello kagent"}],
                }
            },
        },
    )
    assert rpc.status_code == 200
    payload = rpc.json()
    assert payload["id"] == "1"
    assert "error" not in payload or payload["error"] is None
