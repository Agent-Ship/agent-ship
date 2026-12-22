"""Tests for A2UI 1.0 wire models, spec flag, and per-turn output channel."""

from __future__ import annotations

import pytest
from agentship.a2ui import (
    A2UI_VERSION,
    A2UIMessage,
    build_emit_a2ui_tool,
    emit_a2ui,
)
from agentship.engines.base import Engine, EngineCapabilities, Result
from agentship.runtime import RunnableAgent
from agentship.spec import AgentSpec
from pydantic import ValidationError


def test_create_surface_round_trips_to_camel_case_wire() -> None:
    msg = A2UIMessage.model_validate(
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "intake-form",
                "catalogId": "basic",
                "components": [{"id": "root", "component": "Text", "text": "Hello"}],
                "dataModel": {"name": "Alice"},
            },
        }
    )
    wire = msg.to_wire()
    assert wire["version"] == A2UI_VERSION
    assert wire["createSurface"]["surfaceId"] == "intake-form"
    assert wire["createSurface"]["dataModel"] == {"name": "Alice"}


def test_update_data_model_preserves_explicit_null_deletion() -> None:
    msg = A2UIMessage.model_validate(
        {
            "version": "1.0",
            "updateDataModel": {"surfaceId": "s1", "path": "/temp", "value": None},
        }
    )
    wire = msg.to_wire()
    assert wire == {
        "version": "1.0",
        "updateDataModel": {"surfaceId": "s1", "path": "/temp", "value": None},
    }


def test_envelope_requires_exactly_one_payload_key() -> None:
    with pytest.raises(ValidationError):
        A2UIMessage.model_validate({"version": "1.0"})
    with pytest.raises(ValidationError):
        A2UIMessage.model_validate(
            {
                "version": "1.0",
                "createSurface": {"surfaceId": "s1"},
                "deleteSurface": {"surfaceId": "s1"},
            }
        )


def test_envelope_rejects_unknown_version_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        A2UIMessage.model_validate({"version": "0.9", "deleteSurface": {"surfaceId": "s1"}})
    with pytest.raises(ValidationError):
        A2UIMessage.model_validate(
            {"version": "1.0", "createSurface": {"surfaceId": "s1", "theme": {"color": "red"}}}
        )


def test_agent_spec_a2ui_defaults_false_and_accepts_true() -> None:
    assert AgentSpec(name="plain").a2ui is False
    assert AgentSpec(name="ui", a2ui=True).a2ui is True


async def test_emit_a2ui_tool_reports_validation_errors_without_raising() -> None:
    tool = build_emit_a2ui_tool()
    out = await tool.run(message={"version": "1.0"})
    assert "invalid A2UI 1.0 message" in out


async def test_runnable_agent_attaches_ctx_a2ui_messages_to_result() -> None:
    class _EmittingEngine(Engine):
        name = "emitting-test"
        capabilities = EngineCapabilities()

        def build(self, spec: AgentSpec, authored=None):
            return spec

        async def run(self, compiled, text, ctx):
            emit_a2ui({"version": "1.0", "createSurface": {"surfaceId": "s1"}})
            return Result(output="Please fill out the form.")

    agent = RunnableAgent(AgentSpec(name="ui", a2ui=True), _EmittingEngine(), None)
    result = await agent.run("start")
    assert result.output == "Please fill out the form."
    assert result.a2ui == [{"version": "1.0", "createSurface": {"surfaceId": "s1"}}]
