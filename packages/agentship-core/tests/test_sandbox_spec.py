"""The ``sandbox:`` spec block core keeps: secure defaults, validation, and the engine gate."""

from __future__ import annotations

import pytest
from agentship.engines.base import EngineCapabilities
from agentship.errors import CapabilityError, SpecError
from agentship.spec import ISOLATION_LEVELS, AgentSpec, MemberSpec, SandboxSpec
from pydantic import ValidationError


def test_defaults_are_secure() -> None:
    spec = SandboxSpec()
    assert (spec.runner, spec.isolation, spec.network) == ("docker", "gvisor", "none")
    assert spec.tools == ["run_python"] and spec.memory_bytes == 256 * 1024 * 1024
    assert ISOLATION_LEVELS == ("process", "container", "gvisor", "microvm")


def test_runner_is_any_name_resolved_at_build_not_load() -> None:
    assert SandboxSpec(runner="e2b", options={"template": "base"}).runner == "e2b"


@pytest.mark.parametrize(
    "bad", [{"memory": "lots"}, {"timeout_s": 0}, {"tools": []}, {"isolation": "vibes"}, {"x": 1}]
)
def test_bad_fields_are_rejected(bad: dict) -> None:
    with pytest.raises(ValidationError):
        SandboxSpec(**bad)


def test_supervisor_cannot_declare_a_sandbox() -> None:
    with pytest.raises(SpecError, match="Declare `sandbox` on each member"):
        AgentSpec(name="team", model="x", members=[MemberSpec(name="m")], sandbox=SandboxSpec())


def test_engine_without_the_capability_rejects_the_block() -> None:
    spec = AgentSpec(name="a", engine="echo", sandbox=SandboxSpec())
    with pytest.raises(CapabilityError, match="cannot run code in a sandbox"):
        EngineCapabilities().assert_supports_spec(spec)
    EngineCapabilities(sandbox=True).assert_supports_spec(spec)
