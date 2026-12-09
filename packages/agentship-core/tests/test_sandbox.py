"""ADR 0009 — sandboxes: the ``sandbox:`` spec block, the isolation gate, and the backends.

The ``subprocess`` backend runs everywhere, so its behaviour (exec, timeout, caps, no inherited
env) is covered unconditionally.
"""

from __future__ import annotations

import asyncio

import pytest
from agentship.engines.base import EngineCapabilities
from agentship.errors import CapabilityError, SpecError
from agentship.sandbox import SANDBOXES, build_sandbox, isolation_rank
from agentship.spec import AgentSpec, MemberSpec, SandboxSpec
from pydantic import ValidationError

LOCAL = SandboxSpec(backend="subprocess", isolation="process", timeout_s=5)


def _run(coro):
    return asyncio.run(coro)


# --- spec -----------------------------------------------------------------------------------


def test_spec_defaults_are_secure() -> None:
    spec = SandboxSpec()
    assert (spec.backend, spec.isolation, spec.network) == ("docker", "gvisor", "none")
    assert spec.tools == ["run_python"]
    assert spec.memory_bytes == 256 * 1024 * 1024


@pytest.mark.parametrize("bad", [{"memory": "lots"}, {"timeout_s": 0}, {"tools": []}, {"x": 1}])
def test_spec_rejects_bad_fields(bad: dict) -> None:
    with pytest.raises(ValidationError):
        SandboxSpec(**bad)


def test_supervisor_cannot_declare_a_sandbox() -> None:
    with pytest.raises(SpecError, match="Declare `sandbox` on each member"):
        AgentSpec(name="team", model="x", members=[MemberSpec(name="m")], sandbox=SandboxSpec())


def test_engine_without_sandbox_capability_rejects_the_block() -> None:
    spec = AgentSpec(name="a", engine="echo", sandbox=LOCAL)
    with pytest.raises(CapabilityError, match="cannot run code in a sandbox"):
        EngineCapabilities().assert_supports_spec(spec)
    EngineCapabilities(sandbox=True).assert_supports_spec(spec)


# --- isolation gate -------------------------------------------------------------------------


def test_isolation_levels_are_ordered() -> None:
    ranks = [isolation_rank(level) for level in ("process", "container", "gvisor", "microvm")]
    assert ranks == sorted(ranks)
    with pytest.raises(SpecError):
        isolation_rank("vibes")


def test_subprocess_backend_refuses_any_real_isolation_demand() -> None:
    with pytest.raises(CapabilityError, match="provides only 'process'"):
        build_sandbox(SandboxSpec(backend="subprocess", isolation="container"))


def test_unknown_backend_is_a_spec_error() -> None:
    with pytest.raises(SpecError, match="no sandbox backend registered as 'firecracker'"):
        build_sandbox(SandboxSpec(backend="firecracker"))
    assert "subprocess" in SANDBOXES.names()


# --- subprocess backend ---------------------------------------------------------------------


def test_subprocess_runs_python_out_of_process() -> None:
    result = _run(build_sandbox(LOCAL).run_python("import os; print(os.getpid(), 6 * 7)"))
    pid, answer = result.stdout.split()
    assert result.exit_code == 0 and answer == "42"
    assert int(pid) != __import__("os").getpid()


def test_subprocess_does_not_inherit_the_agents_secrets(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    code = "import os; print(os.environ.get('OPENAI_API_KEY'))"
    assert _run(build_sandbox(LOCAL).run_python(code)).stdout.strip() == "None"


def test_subprocess_reports_failures_and_timeouts() -> None:
    failed = _run(build_sandbox(LOCAL).run_python("raise SystemExit(3)"))
    assert failed.exit_code == 3
    slow = SandboxSpec(backend="subprocess", isolation="process", timeout_s=0.5)
    hung = _run(build_sandbox(slow).run_python("while True: pass"))
    assert hung.timed_out and hung.exit_code is None
    assert "timed out" in hung.render()


def test_output_is_capped() -> None:
    spec = SandboxSpec(backend="subprocess", isolation="process", max_output_bytes=10)
    result = _run(build_sandbox(spec).run_python("print('x' * 1000)"))
    assert result.truncated and len(result.stdout) == 10
