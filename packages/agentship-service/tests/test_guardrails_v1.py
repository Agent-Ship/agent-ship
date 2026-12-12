"""The v1 surface under guardrails: blocks become problem+json, streams never leak.

The service's job here is narrow and strict: a :class:`GuardrailViolation` becomes a
422 problem+json whose detail names the *categories* that fired, and — the rule that
matters — the matched text appears nowhere: not in the body, not in an SSE frame. A
guardrail whose error response echoes the PII it caught would be the leak it exists
to prevent, so that is asserted on the wire, not just in the unit tests.
"""

from __future__ import annotations

import json

from agentship.auth import ApiKeyAuthProvider, EnvApiKeyStore
from agentship.runtime import build_agent
from agentship.spec import AgentSpec, GuardrailsSpec
from agentship_service import AgentRegistry, create_app
from fastapi.testclient import TestClient

EMAIL = "john@example.com"
_KEYS = json.dumps([{"key": "full", "user": "u1", "tenant": "acme", "scopes": ["*"]}])


def _client(checks: list[dict]) -> TestClient:
    """A client over one guarded echo agent."""
    agents = AgentRegistry(
        [
            build_agent(
                AgentSpec(
                    name="guarded",
                    engine="echo",
                    streaming=True,
                    guardrails=GuardrailsSpec(checks=checks),
                )
            ),
        ]
    )
    auth = ApiKeyAuthProvider(EnvApiKeyStore(raw=_KEYS))
    return TestClient(create_app(auth=auth, agents=agents))


def _parse_sse(lines) -> list[dict]:
    """Collect the ``data:`` payloads of an SSE stream (same shape the v1 tests read).

    Each frame's JSON carries its own ``type``/``seq``/``data``, so the type lives in
    the payload, not in an ``event:`` line.
    """
    events: list[dict] = []
    for line in lines:
        text = line.decode() if isinstance(line, bytes) else line
        if text.startswith("data:"):
            events.append(json.loads(text[len("data:") :].strip()))
    return events


def test_blocked_input_is_422_naming_categories_and_never_the_text():
    """An input that trips a blocking rail is refused with the categories — not the content."""
    client = _client([{"guardrail": "pii_patterns", "stages": ["input"]}])
    resp = client.post(
        "/v1/agents/guarded:invoke",
        headers={"x-api-key": "full"},
        json={"input": f"write to {EMAIL}"},
    )
    assert resp.status_code == 422
    assert resp.headers["content-type"].startswith("application/problem+json")
    body = resp.json()
    assert body["code"] == "guardrail_violation"
    assert "pii.email" in body["detail"]
    assert "input" in body["detail"]  # the stage is named so the caller knows where it fired
    assert EMAIL not in resp.text  # the rail's catch does not come back through the door


def test_blocked_output_is_422_too():
    """An output block is a policy refusal as well — the answer is not delivered."""
    client = _client([{"guardrail": "pii_patterns", "stages": ["output"]}])
    resp = client.post(
        "/v1/agents/guarded:invoke",
        headers={"x-api-key": "full"},
        json={"input": f"write to {EMAIL}"},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == "guardrail_violation"
    assert "output" in body["detail"]
    assert EMAIL not in resp.text


def test_a_blocked_stream_carries_an_error_frame_and_none_of_the_answer():
    """The hold means the client sees the error frame — and no content frame with the PII."""
    client = _client([{"guardrail": "pii_patterns", "stages": ["output"], "action": "block"}])
    with client.stream(
        "POST",
        "/v1/agents/guarded:stream",
        headers={"x-api-key": "full"},
        json={"input": f"write to {EMAIL}"},
    ) as resp:
        assert resp.status_code == 200  # the stream opens; the failure is a frame, not a status
        events = _parse_sse(resp.iter_lines())

    types = [e["type"] for e in events]
    assert "error" in types
    assert "content" not in types  # the held answer never reached the wire
    error = next(e for e in events if e["type"] == "error")
    assert "pii.email" in json.dumps(error["data"])
    assert EMAIL not in json.dumps(error["data"])
    # Machine-readable, like the non-stream 422 — a client need not string-match the detail.
    assert error["data"]["code"] == "guardrail_violation"
    assert error["data"]["stage"] == "output"
    assert "pii.email" in error["data"]["categories"]


def test_a_redacting_stream_never_emits_the_pii():
    """Redaction happens before the frame is built: the content frame carries the mask."""
    client = _client([{"guardrail": "pii_patterns", "stages": ["output"], "action": "redact"}])
    with client.stream(
        "POST",
        "/v1/agents/guarded:stream",
        headers={"x-api-key": "full"},
        json={"input": f"write to {EMAIL}"},
    ) as resp:
        events = _parse_sse(resp.iter_lines())

    content = [e for e in events if e["type"] == "content"]
    assert content, "the guarded stream should still deliver a (checked) answer"
    assert all(EMAIL not in json.dumps(e["data"]) for e in content)
    assert any("[redacted:pii.email]" in json.dumps(e["data"]) for e in content)


def test_an_unguarded_agent_is_untouched():
    """The rail's plumbing costs nothing where no checks are declared."""
    client = _client([])
    resp = client.post(
        "/v1/agents/guarded:invoke",
        headers={"x-api-key": "full"},
        json={"input": f"write to {EMAIL}"},
    )
    assert resp.status_code == 200
    assert resp.json()["output"] == f"echo: write to {EMAIL}"


def test_a_guarded_stream_surfaces_guard_frames_ahead_of_the_answer():
    """The decisions ride the stream: a ``guard`` frame per check that ran, carrying
    stage/verdict/validator — never the matched text — so a client (Studio) can show
    the rail ran and what it decided instead of guessing from a collapsed trace panel."""
    client = _client(
        [
            {"guardrail": "pii_patterns", "stages": ["input"], "action": "log"},
            {"guardrail": "pii_patterns", "stages": ["output"], "action": "redact"},
        ]
    )
    with client.stream(
        "POST",
        "/v1/agents/guarded:stream",
        headers={"x-api-key": "full"},
        json={"input": f"write to {EMAIL}"},
    ) as resp:
        events = _parse_sse(resp.iter_lines())

    guards = [e for e in events if e["type"] == "guard"]
    assert [e["data"] for e in guards] == [
        {"stage": "input", "verdict": "log", "validator": "pii_patterns"},
        {"stage": "output", "verdict": "redact", "validator": "pii_patterns"},
    ]
    # The verdict frames lead the answer, and the answer is still checked.
    types = [e["type"] for e in events]
    assert types.index("guard") < types.index("content")
    content = [e for e in events if e["type"] == "content"]
    assert all(EMAIL not in json.dumps(e["data"]) for e in content)
    # And the frames themselves never carry the matched text — same rule as the error.
    assert all(EMAIL not in json.dumps(e["data"]) for e in guards)
