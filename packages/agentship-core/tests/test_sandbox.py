"""ADR 0009 — sandboxes: the ``sandbox:`` spec block, the isolation gate, and the two backends.

The ``subprocess`` backend runs everywhere, so its behaviour (exec, timeout, caps, no inherited
env) is covered unconditionally. The ``docker`` backend's hardening is pinned offline through the
exact ``docker run`` argv it composes; the tests that start real containers — including under
gVisor — run only on a host with a Docker daemon (and ``runsc`` for the gVisor ones).
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess

import pytest
from agentship.engines.base import EngineCapabilities
from agentship.errors import CapabilityError, SpecError
from agentship.sandbox import SANDBOXES, build_sandbox, isolation_rank, sandbox_tools
from agentship.sandbox.docker import DockerSandbox, SandboxUnavailable
from agentship.spec import AgentSpec, MemberSpec, SandboxSpec
from pydantic import ValidationError

LOCAL = SandboxSpec(backend="subprocess", isolation="process", timeout_s=5)


def _run(coro):
    return asyncio.run(coro)


def _docker_runtimes() -> set[str] | None:
    """The runtimes a reachable Docker daemon offers, or ``None`` when there is no daemon."""
    if shutil.which("docker") is None:
        return None
    proc = subprocess.run(
        ["docker", "info", "--format", "{{json .Runtimes}}"], capture_output=True, text=True
    )
    if proc.returncode != 0:
        return None
    return set(json.loads(proc.stdout or "{}"))


_RUNTIMES = _docker_runtimes()
needs_docker = pytest.mark.skipif(_RUNTIMES is None, reason="no Docker daemon on this host")
needs_gvisor = pytest.mark.skipif(
    not _RUNTIMES or "runsc" not in _RUNTIMES, reason="gVisor runtime (runsc) not installed"
)
#: Docker Hub rate-limits anonymous pulls; the GCR mirror serves the same official image.
IMAGE = "mirror.gcr.io/library/python:3.13-slim"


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


def test_docker_runc_cannot_satisfy_gvisor() -> None:
    with pytest.raises(CapabilityError, match="provides only 'container'"):
        build_sandbox(SandboxSpec(runtime="runc", isolation="gvisor"))


@pytest.mark.parametrize(
    ("runtime", "isolation", "expected"),
    [(None, "gvisor", "gvisor"), ("runsc", "container", "gvisor"),
     (None, "container", "container"), ("kata-qemu", "microvm", "microvm")],
)  # fmt: skip
def test_docker_isolation_follows_runtime(runtime, isolation, expected) -> None:
    sandbox = build_sandbox(SandboxSpec(runtime=runtime, isolation=isolation))
    assert sandbox.isolation == expected


def test_unknown_backend_is_a_spec_error() -> None:
    with pytest.raises(SpecError, match="no sandbox backend registered as 'firecracker'"):
        build_sandbox(SandboxSpec(backend="firecracker"))
    assert {"docker", "subprocess"} <= set(SANDBOXES.names())


# --- docker argv (offline) ------------------------------------------------------------------


def test_docker_run_args_lock_the_container_down() -> None:
    sandbox = DockerSandbox(SandboxSpec(memory="128m", cpus=0.5, pids_limit=32), agent="coder")
    args = sandbox.run_args("box")
    joined = " ".join(args)
    for flag in (
        "--rm",
        "--runtime runsc",
        "--network none",
        "--read-only",
        "--tmpfs /tmp:rw,size=64m",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--user 65534:65534",
        "--pids-limit 32",
        "--memory 128m",
        "--cpus 0.5",
        "--label agentship.agent=coder",
    ):
        assert flag in joined, flag
    assert args[-1] == "python:3.13-slim"


def test_docker_missing_binary_is_reported_not_crashed() -> None:
    sandbox = DockerSandbox(SandboxSpec(binary="definitely-not-docker"))
    with pytest.raises(SandboxUnavailable, match="needs the 'definitely-not-docker' CLI"):
        _run(sandbox.run_python("print(1)"))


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


def test_tools_bind_to_the_sandbox() -> None:
    spec = SandboxSpec(backend="subprocess", isolation="process", tools=["run_python", "run_shell"])
    tools = {tool.name: tool for tool in sandbox_tools(build_sandbox(spec))}
    assert set(tools) == {"run_python", "run_shell"}
    assert "no network access" in tools["run_python"].description
    assert not tools["run_python"].side_effecting
    assert "exit code 0" in _run(tools["run_shell"].run(command="echo hi"))
    networked = SandboxSpec(backend="subprocess", isolation="process", network="bridge")
    assert sandbox_tools(build_sandbox(networked))[0].side_effecting


# --- real containers ------------------------------------------------------------------------


@needs_docker
def test_docker_container_is_locked_down() -> None:
    sandbox = build_sandbox(SandboxSpec(image=IMAGE, isolation="container", timeout_s=60))
    code = (
        "import os, socket\n"
        "print(os.getuid())\n"
        "try:\n    open('/etc/x', 'w')\nexcept OSError:\n    print('ro')\n"
        "try:\n    socket.create_connection(('1.1.1.1', 53), timeout=2)\n"
        "except OSError:\n    print('offline')\n"
    )
    result = _run(sandbox.run_python(code))
    assert result.exit_code == 0, result.render()
    assert result.stdout.split() == ["65534", "ro", "offline"]


@needs_gvisor
def test_gvisor_sandbox_runs_on_a_user_space_kernel() -> None:
    sandbox = build_sandbox(SandboxSpec(image=IMAGE, timeout_s=60))
    assert sandbox.isolation == "gvisor"
    result = _run(sandbox.run_shell("dmesg 2>/dev/null | head -1; uname -r"))
    assert result.exit_code == 0, result.render()
    assert "gvisor" in result.stdout.lower() or "4.4.0" in result.stdout


@needs_gvisor
def test_gvisor_sandbox_is_killed_at_the_timeout() -> None:
    sandbox = build_sandbox(SandboxSpec(image=IMAGE, timeout_s=5))
    _run(sandbox.run_python("print(1)"))  # warm the image so the timeout measures the code
    result = _run(sandbox.run_python("while True: pass"))
    assert result.timed_out
