"""End-to-end transport tests for A2UI 1.0 over REST, SSE, WebSocket, and A2A."""

from __future__ import annotations

import json

from agentship.a2ui import A2UI_A2A_EXTENSION_URI, A2UI_MIME_TYPE, emit_a2ui
from agentship.auth import ApiKeyAuthProvider, EnvApiKeyStore
from agentship.engines.base import Engine, EngineCapabilities, Event, Result
from agentship.runtime import RunnableAgent
from agentship.spec import A2aExposeSpec, AgentSpec
from agentship_service import AgentRegistry, create_app
from fastapi.testclient import TestClient

_SURFACE = {
    "version": "1.0",
    "createSurface": {
        "surfaceId": "form-1",
        "components": [{"id": "root", "component": "Text", "text": "Hello"}],
    },
}


class _UIEngine(Engine):
    name = "ui-test"
    capabilities = EngineCapabilities(streaming=True)

    def build(self, spec: AgentSpec, authored=None):
        return spec

    async def run(self, compiled, text, ctx):
        emit_a2ui(_SURFACE)
        return Result(output="Form opened.")

    async def stream(self, compiled, text, ctx):
        yield Event(type="a2ui", data=_SURFACE)
        yield Event(type="content", data="Form opened.")
        yield Event(type="done")


def _client() -> TestClient:
    spec = AgentSpec(
        name="ui-agent",
        a2ui=True,
        streaming=True,
        a2a=A2aExposeSpec(expose=True, security=["apiKey"]),
    )
    agent = RunnableAgent(spec, _UIEngine(), spec)
    registry = AgentRegistry([agent])
    keys = json.dumps([{"key": "test-key", "user": "u1", "tenant": "acme", "scopes": ["*"]}])
    auth = ApiKeyAuthProvider(EnvApiKeyStore(raw=keys))
    return TestClient(create_app(auth=auth, agents=registry))


def test_rest_invoke_returns_a2ui_separately_from_text() -> None:
    client = _client()
    resp = client.post(
        "/v1/agents/ui-agent:invoke",
        headers={"X-API-Key": "test-key"},
        json={"input": "open form"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["output"] == "Form opened."
    assert body["a2ui"] == [_SURFACE]


def test_sse_stream_emits_typed_a2ui_frame_and_clean_content() -> None:
    client = _client()
    resp = client.post(
        "/v1/agents/ui-agent:stream",
        headers={"X-API-Key": "test-key"},
        json={"input": "open form"},
    )
    assert resp.status_code == 200
    frames = [
        json.loads(line[len("data: ") :])
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]
    a2ui_frames = [f for f in frames if f["type"] == "a2ui"]
    content_frames = [f for f in frames if f["type"] == "content"]
    assert len(a2ui_frames) == 1
    assert a2ui_frames[0]["data"] == _SURFACE
    assert content_frames[0]["data"] == {"content": "Form opened."}


def test_websocket_live_emits_a2ui_frame() -> None:
    client = _client()
    with client.websocket_connect(
        "/v1/agents/ui-agent/live", headers={"X-API-Key": "test-key"}
    ) as ws:
        ws.send_json({"input": "open form"})
        frames = []
        for _ in range(4):
            frame = ws.receive_json()
            frames.append(frame)
            if frame["type"] == "done":
                break
    a2ui_frames = [f for f in frames if f["type"] == "a2ui"]
    assert len(a2ui_frames) == 1
    assert a2ui_frames[0]["data"] == _SURFACE


def test_a2a_card_send_and_stream_carry_a2ui_extension_and_data_parts() -> None:
    client = _client()
    card = client.get("/a2a/ui-agent/.well-known/agent-card.json").json()
    exts = card["capabilities"].get("extensions", [])
    assert any(e["uri"] == A2UI_A2A_EXTENSION_URI for e in exts)

    send = client.post(
        "/a2a/ui-agent",
        headers={"X-API-Key": "test-key"},
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "message/send",
            "params": {"message": {"role": "user", "parts": [{"kind": "text", "text": "go"}]}},
        },
    ).json()
    parts = send["result"]["parts"]
    assert parts[0] == {"kind": "text", "text": "Form opened."}
    assert parts[1] == {
        "kind": "data",
        "data": _SURFACE,
        "metadata": {"mimeType": A2UI_MIME_TYPE},
    }

    stream = client.post(
        "/a2a/ui-agent",
        headers={"X-API-Key": "test-key"},
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "message/stream",
            "params": {"message": {"role": "user", "parts": [{"kind": "text", "text": "go"}]}},
        },
    )
    assert stream.status_code == 200
    events = [
        json.loads(line[len("data: ") :])["result"]
        for line in stream.text.splitlines()
        if line.startswith("data: ")
    ]
    data_parts = [
        p
        for ev in events
        for p in (ev.get("status", {}).get("message") or {}).get("parts", [])
        if p.get("kind") == "data"
    ]
    assert data_parts == [
        {"kind": "data", "data": _SURFACE, "metadata": {"mimeType": A2UI_MIME_TYPE}}
    ]
