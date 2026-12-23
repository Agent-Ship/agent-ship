"""The asset surface: upload, retrieval, tenant scoping, and turns that carry images.

Drives the assembled app end to end — authenticate → upload → reference in a turn — with a
vision-capable agent whose model is a recording stub, so what the assertions check is what
reached the model boundary, not what any provider noticed.
"""

from __future__ import annotations

import json
import struct
import zlib

import pytest
from agentship.auth import ApiKeyAuthProvider, EnvApiKeyStore
from agentship.media.assets import MemoryAssetSink, configure_asset_sink
from agentship.runtime import build_agent
from agentship.spec import AgentSpec
from agentship_service import AgentRegistry, create_app
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

#: Two keys in two tenants so cross-tenant access can be proved impossible.
_KEYS = json.dumps(
    [
        {"key": "alice-key", "user": "u1", "tenant": "acme", "scopes": ["*"]},
        {"key": "bob-key", "user": "u2", "tenant": "beta", "scopes": ["*"]},
    ]
)


def _png(width: int = 2, height: int = 2) -> bytes:
    """A minimal valid PNG."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


class _RecordsMessages(FakeMessagesListChatModel):
    """A model that records what it was invoked with."""

    seen: list = []

    def __init__(self) -> None:
        super().__init__(responses=[AIMessage(content="a picture, described")])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.outputs import ChatGeneration, ChatResult

        self.seen.append(list(messages))
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="a picture, described"))]
        )


@pytest.fixture
def client(monkeypatch):
    """A test client serving one vision-capable langgraph agent over a recording model."""
    import agentship_langgraph.models as models_module

    model = _RecordsMessages()
    monkeypatch.setattr(models_module, "resolve_model", lambda *a, **k: model)
    configure_asset_sink(MemoryAssetSink())
    agents = AgentRegistry(
        [
            build_agent(
                AgentSpec(name="viewer", engine="langgraph", model="openai/gpt-4o-mini", prompt="x")
            )
        ]
    )
    auth = ApiKeyAuthProvider(EnvApiKeyStore(raw=_KEYS))
    return TestClient(create_app(auth=auth, agents=agents)), model


def test_upload_stores_and_returns_ref(client) -> None:
    """A valid upload is stored under the caller's tenant and the ref describes it."""
    test_client, _ = client
    resp = test_client.post(
        "/v1/assets",
        headers={"x-api-key": "alice-key", "content-type": "image/png"},
        content=_png(),
    )
    assert resp.status_code == 201
    ref = resp.json()
    assert ref["asset_id"].startswith("acme/")
    assert ref["mime"] == "image/png"
    assert ref["size_bytes"] > 0


def test_upload_rejects_non_image(client) -> None:
    """A non-image content type is a 415, nothing stored."""
    test_client, _ = client
    resp = test_client.post(
        "/v1/assets",
        headers={"x-api-key": "alice-key", "content-type": "text/plain"},
        content=b"hi",
    )
    assert resp.status_code == 415


def test_upload_requires_auth(client) -> None:
    """No credential → 401 before anything is read."""
    test_client, _ = client
    resp = test_client.post("/v1/assets", headers={"content-type": "image/png"}, content=_png())
    assert resp.status_code == 401


def test_get_asset_serves_bytes_to_owning_tenant(client) -> None:
    """The rendering path returns the stored bytes with their mime."""
    test_client, _ = client
    data = _png()
    ref = test_client.post(
        "/v1/assets", headers={"x-api-key": "alice-key", "content-type": "image/png"}, content=data
    ).json()
    resp = test_client.get(f"/v1/assets/{ref['asset_id']}", headers={"x-api-key": "alice-key"})
    assert resp.status_code == 200
    assert resp.content == data
    assert resp.headers["content-type"] == "image/png"


def test_get_asset_cross_tenant_is_404(client) -> None:
    """Another tenant cannot read the asset — same 404 as a missing one, no probing."""
    test_client, _ = client
    ref = test_client.post(
        "/v1/assets",
        headers={"x-api-key": "alice-key", "content-type": "image/png"},
        content=_png(),
    ).json()
    resp = test_client.get(f"/v1/assets/{ref['asset_id']}", headers={"x-api-key": "bob-key"})
    assert resp.status_code == 404


def test_turn_with_asset_reaches_model_as_image_block(client) -> None:
    """End to end over HTTP: upload → invoke with the asset id → the model sees the image."""
    test_client, model = client
    ref = test_client.post(
        "/v1/assets",
        headers={"x-api-key": "alice-key", "content-type": "image/png"},
        content=_png(),
    ).json()
    resp = test_client.post(
        "/v1/agents/viewer:invoke",
        headers={"x-api-key": "alice-key"},
        json={"input": "what is in this picture?", "assets": [ref["asset_id"]]},
    )
    assert resp.status_code == 200
    assert resp.json()["output"] == "a picture, described"
    human = next(m for m in model.seen[-1] if m.__class__.__name__ == "HumanMessage")
    assert isinstance(human.content, list)
    assert any(
        isinstance(b, dict)
        and str((b.get("image_url") or {}).get("url", "")).startswith("data:image/png")
        for b in human.content
    )


def test_turn_with_unknown_asset_is_404(client) -> None:
    """An asset id that does not exist (or is not the caller's) is a 404 before the turn runs."""
    test_client, _ = client
    resp = test_client.post(
        "/v1/agents/viewer:invoke",
        headers={"x-api-key": "alice-key"},
        json={"input": "hi", "assets": ["acme/" + "0" * 64]},
    )
    assert resp.status_code == 404


def test_turn_with_other_tenants_asset_is_404(client) -> None:
    """Bob cannot attach Alice's upload to his turn — tenant isolation on input too."""
    test_client, _ = client
    ref = test_client.post(
        "/v1/assets",
        headers={"x-api-key": "alice-key", "content-type": "image/png"},
        content=_png(),
    ).json()
    resp = test_client.post(
        "/v1/agents/viewer:invoke",
        headers={"x-api-key": "bob-key"},
        json={"input": "hi", "assets": [ref["asset_id"]]},
    )
    assert resp.status_code == 404


def test_stream_turn_with_asset(client) -> None:
    """The SSE path accepts assets identically."""
    test_client, model = client
    ref = test_client.post(
        "/v1/assets",
        headers={"x-api-key": "alice-key", "content-type": "image/png"},
        content=_png(),
    ).json()
    resp = test_client.post(
        "/v1/agents/viewer:stream",
        headers={"x-api-key": "alice-key"},
        json={"input": "look", "assets": [ref["asset_id"]]},
    )
    assert resp.status_code == 200
    assert "done" in resp.text
