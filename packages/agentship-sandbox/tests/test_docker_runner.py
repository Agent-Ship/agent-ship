"""The ``docker`` runner: its hardening argv offline, and the conformance kit on real containers."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess

import pytest
from agentship.errors import CapabilityError
from agentship.spec import SandboxSpec
from agentship_sandbox import SandboxUnavailable, build_runner
from agentship_sandbox.conformance import verify_runner
from agentship_sandbox.runners.docker import DockerRunner

#: Docker Hub rate-limits anonymous pulls; the GCR mirror serves the same official image.
IMAGE = "mirror.gcr.io/library/python:3.13-slim"


def _docker_runtimes() -> set[str] | None:
    if shutil.which("docker") is None:
        return None
    info = subprocess.run(
        ["docker", "info", "--format", "{{json .Runtimes}}"], capture_output=True, text=True
    )
    return set(json.loads(info.stdout or "{}")) if info.returncode == 0 else None


_RUNTIMES = _docker_runtimes()
needs_docker = pytest.mark.skipif(_RUNTIMES is None, reason="no Docker daemon on this host")
needs_gvisor = pytest.mark.skipif(
    not _RUNTIMES or "runsc" not in _RUNTIMES, reason="gVisor runtime (runsc) not installed"
)


def _spec(**fields) -> SandboxSpec:
    options = {"image": IMAGE, **fields.pop("options", {})}
    return SandboxSpec(runner="docker", options=options, **fields)


@pytest.mark.parametrize(
    ("runtime", "isolation", "expected"),
    [(None, "gvisor", "gvisor"), ("runsc", "container", "gvisor"),
     (None, "container", "container"), ("kata-qemu", "microvm", "microvm")],
)  # fmt: skip
def test_isolation_follows_the_runtime(runtime, isolation, expected) -> None:
    runner = build_runner(_spec(isolation=isolation, options={"runtime": runtime}))
    assert runner.isolation == expected


def test_runc_cannot_satisfy_gvisor() -> None:
    with pytest.raises(CapabilityError, match="provides only 'container'"):
        build_runner(_spec(options={"runtime": "runc"}))


def test_run_args_lock_the_container_down() -> None:
    spec = _spec(memory="128m", options={"cpus": 0.5, "pids_limit": 32})
    args = DockerRunner(spec, agent="coder").run_args("box")
    joined = " ".join(args)
    for flag in (
        "--rm", "--runtime runsc", "--network none", "--read-only", "--tmpfs /tmp:rw,size=64m",
        "--cap-drop ALL", "--security-opt no-new-privileges", "--user 65534:65534",
        "--pids-limit 32", "--memory 128m", "--cpus 0.5", "--label agentship.agent=coder",
    ):  # fmt: skip
        assert flag in joined, flag
    assert args[-1] == IMAGE


def test_missing_cli_is_reported_not_crashed() -> None:
    runner = build_runner(_spec(options={"binary": "definitely-not-docker"}))
    with pytest.raises(SandboxUnavailable, match="needs 'definitely-not-docker' on PATH"):
        asyncio.run(runner.run_python("print(1)"))


@needs_docker
def test_plain_container_passes_the_conformance_kit() -> None:
    asyncio.run(verify_runner(_spec(isolation="container", timeout_s=5)))


@needs_docker
def test_container_is_non_root_and_read_only() -> None:
    runner = build_runner(_spec(isolation="container", timeout_s=60))
    code = "import os\nprint(os.getuid())\ntry:\n    open('/etc/x', 'w')\nexcept OSError:\n"
    code += "    print('ro')\n"
    result = asyncio.run(runner.run_python(code))
    assert result.stdout.split() == ["65534", "ro"], result.render()


@needs_gvisor
def test_gvisor_passes_the_conformance_kit() -> None:
    asyncio.run(verify_runner(_spec(timeout_s=5)))
