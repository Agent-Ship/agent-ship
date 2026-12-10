"""The ``docker`` backend: one fresh, locked-down container per call, under gVisor by default.

We do not reimplement a container runtime or a sandbox runtime. The isolation is Docker's
(namespaces, cgroups, seccomp) plus, when ``runtime: runsc``, gVisor's user-space kernel; this
module only composes the ``docker run`` flags that lock a container down and enforces the timeout.
It drives the ``docker`` CLI rather than the Docker SDK so core stays dependency-free, and so a
Podman host works by setting ``binary: podman``.

Every container is started with: no network (unless the spec opts in), a read-only root
filesystem with a small ``/tmp`` tmpfs as the only writable path, all Linux capabilities dropped,
``no-new-privileges``, the ``nobody`` user, and pids/memory/CPU limits. It is removed on exit and
killed by name if it outlives the timeout.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import ClassVar

from ..errors import AgentShipError
from .base import ExecResult, Sandbox

#: Docker runtimes whose isolation is stronger than a plain container, by name prefix.
_RUNTIME_ISOLATION: dict[str, str] = {"runsc": "gvisor", "kata": "microvm"}


class SandboxUnavailable(AgentShipError):
    """The sandbox could not be started — no Docker daemon, or the requested runtime is missing."""


class DockerSandbox(Sandbox):
    """Run each call in ``docker run --rm`` with the hardening flags in the module docstring."""

    backend: ClassVar[str] = "docker"

    def __init__(self, spec, *, agent: str = "agent") -> None:
        """Resolve the runtime: explicit ``runtime:``, else ``runsc`` when gVisor is required."""
        super().__init__(spec, agent=agent)
        self.runtime = spec.runtime or ("runsc" if spec.isolation in ("gvisor",) else None)
        self._checked = False

    @property
    def isolation(self) -> str:
        """``gvisor`` under ``runsc``, ``microvm`` under a Kata runtime, else ``container``."""
        for prefix, level in _RUNTIME_ISOLATION.items():
            if self.runtime and self.runtime.startswith(prefix):
                return level
        return "container"

    def run_args(self, name: str) -> list[str]:
        """The ``docker run`` argv prefix (everything before the command) for container ``name``."""
        spec = self.spec
        args = [spec.binary, "run", "--rm", "-i", "--name", name]
        if self.runtime:
            args += ["--runtime", self.runtime]
        args += [
            "--network",
            spec.network,
            "--read-only",
            "--tmpfs",
            "/tmp:rw,size=64m",
            "--workdir",
            "/tmp",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            "65534:65534",
            "--pids-limit",
            str(spec.pids_limit),
            "--memory",
            spec.memory,
            "--cpus",
            str(spec.cpus),
            "--env",
            "HOME=/tmp",
            "--label",
            "agentship.sandbox=1",
            "--label",
            f"agentship.agent={self.agent}",
            spec.image,
        ]
        return args

    async def _preflight(self) -> None:
        """Once per sandbox: the daemon answers and, if a runtime is named, it is registered."""
        if self._checked:
            return
        try:
            proc = await asyncio.create_subprocess_exec(
                self.spec.binary,
                "info",
                "--format",
                "{{json .Runtimes}}",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise SandboxUnavailable(
                f"sandbox backend 'docker' needs the {self.spec.binary!r} CLI on PATH"
            ) from exc
        out, err = await proc.communicate()
        if proc.returncode != 0:
            raise SandboxUnavailable(
                f"sandbox backend 'docker' cannot reach a daemon: {err.decode().strip()}"
            )
        if self.runtime and f'"{self.runtime}"' not in out.decode():
            raise SandboxUnavailable(
                f"docker runtime {self.runtime!r} is not installed on this host (runtimes: "
                f"{out.decode().strip()}) — install gVisor (`runsc install`) or set "
                f"sandbox.runtime / sandbox.isolation explicitly"
            )
        self._checked = True

    async def exec(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        """Start a fresh container for ``argv``; kill it by name at the timeout."""
        await self._preflight()
        name = f"agentship-sbx-{uuid.uuid4().hex[:12]}"
        proc = await asyncio.create_subprocess_exec(
            *self.run_args(name),
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(stdin.encode()), timeout=self.spec.timeout_s
            )
        except TimeoutError:
            killer = await asyncio.create_subprocess_exec(
                self.spec.binary,
                "kill",
                name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            out, err = await proc.communicate()
            stdout, cut_out = self._cap(out)
            stderr, cut_err = self._cap(err)
            return ExecResult(None, stdout, stderr, timed_out=True, truncated=cut_out or cut_err)
        stdout, cut_out = self._cap(out)
        stderr, cut_err = self._cap(err)
        return ExecResult(proc.returncode, stdout, stderr, truncated=cut_out or cut_err)
