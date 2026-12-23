"""``docker``: a fresh, locked-down ``docker run --rm`` per call, under gVisor by default.

Drives the Docker CLI (no SDK dependency), so ``options.binary: podman`` works too."""

from __future__ import annotations

import asyncio
import contextlib
import uuid

from agentship.spec import IsolationLevel
from pydantic import BaseModel, ConfigDict, Field

from .._process import run_with_timeout
from ..contract import ExecResult, Runner, SandboxSession, SandboxUnavailable

#: Runtimes stronger than a plain container, matched by name prefix.
_RUNTIME_ISOLATION: dict[str, IsolationLevel] = {"runsc": "gvisor", "kata": "microvm"}


class DockerOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image: str = "python:3.13-slim"
    #: The OCI runtime. Unset means ``runsc`` when the spec asks for gVisor.
    runtime: str | None = None
    binary: str = "docker"
    python: str = "python"
    cpus: float = Field(default=1.0, gt=0)
    pids_limit: int = Field(default=64, gt=0)


class DockerRunner(Runner):
    """No network, read-only root with a ``/tmp`` tmpfs, no capabilities, ``nobody``, and limits."""

    Options = DockerOptions
    supports_sessions = True

    def __init__(self, spec, *, agent: str = "agent") -> None:
        super().__init__(spec, agent=agent)
        self.runtime = self.options.runtime or ("runsc" if spec.isolation == "gvisor" else None)
        self._preflight_done = False

    @property
    def isolation(self) -> IsolationLevel:
        for prefix, level in _RUNTIME_ISOLATION.items():
            if self.runtime and self.runtime.startswith(prefix):
                return level
        return "container"

    @property
    def python(self) -> str:
        return self.options.python

    def run_args(self, name: str) -> list[str]:
        """The ``docker run`` argv up to and including the image, for container ``name``."""
        spec, opts = self.spec, self.options
        args = [opts.binary, "run", "--rm", "-i", "--name", name]
        if self.runtime:
            args += ["--runtime", self.runtime]
        return args + [
            "--network", spec.network,
            "--read-only",
            "--tmpfs", "/tmp:rw,size=64m",
            "--workdir", "/tmp",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            "--pids-limit", str(opts.pids_limit),
            "--memory", spec.memory,
            "--cpus", str(opts.cpus),
            "--env", "HOME=/tmp",
            "--label", "agentship.sandbox=1",
            "--label", f"agentship.agent={self.agent}",
            opts.image,
        ]  # fmt: skip

    async def _preflight(self) -> None:
        """Once per runner: the daemon answers and the requested runtime is registered."""
        if self._preflight_done:
            return
        binary = self.options.binary
        try:
            proc = await asyncio.create_subprocess_exec(
                binary,
                "info",
                "--format",
                "{{json .Runtimes}}",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise SandboxUnavailable(f"sandbox runner 'docker' needs {binary!r} on PATH") from exc
        out, err = await proc.communicate()
        if proc.returncode != 0:
            raise SandboxUnavailable(
                f"sandbox runner 'docker' cannot reach a daemon: {err.decode()}"
            )
        if self.runtime and f'"{self.runtime}"' not in out.decode():
            raise SandboxUnavailable(
                f"docker runtime {self.runtime!r} is not installed — install gVisor "
                f"(`runsc install`) or set options.runtime / isolation explicitly"
            )
        self._preflight_done = True

    async def exec(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        await self._preflight()
        name = f"agentship-sbx-{uuid.uuid4().hex[:12]}"

        async def kill_container(proc) -> None:
            killer = await asyncio.create_subprocess_exec(
                self.options.binary,
                "kill",
                name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
            with contextlib.suppress(ProcessLookupError):
                proc.kill()

        code, out, err = await run_with_timeout(
            [*self.run_args(name), *argv],
            stdin=stdin,
            timeout_s=self.spec.timeout_s,
            on_timeout=kill_container,
        )
        return self.result(code, out, err)

    async def open_session(self) -> DockerSession:
        """Start the session's container: the ``run`` flags plus a ``/work`` tmpfs, detached."""
        await self._preflight()
        name = f"agentship-sbx-session-{uuid.uuid4().hex[:12]}"
        base = self.run_args(name)
        base.remove("--rm")
        base.remove("-i")
        base.insert(2, "-d")
        base[-1:-1] = ["--tmpfs", "/work:rw,size=64m"]
        proc = await asyncio.create_subprocess_exec(
            *base,
            "sleep",
            "infinity",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        if proc.returncode != 0:
            raise SandboxUnavailable(f"docker session container failed: {err.decode()}")
        return DockerSession(self, name)


class DockerSession(SandboxSession):
    """One long-running container; calls go in through ``docker exec``.

    ``timeout`` inside the container enforces the deadline because killing the
    ``docker exec`` client would leave the sandboxed process running.
    """

    def __init__(self, runner: DockerRunner, name: str) -> None:
        super().__init__(runner.spec)
        self.runner = runner
        self.name = name

    async def _exec(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        timeout_s = self.spec.timeout_s
        args = [
            self.runner.options.binary,
            "exec",
            "-i",
            "--workdir",
            self.workdir,
            self.name,
            "timeout",
            "-k",
            "5",
            str(int(timeout_s) + 1),
            *argv,
        ]

        async def kill_client(proc) -> None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()

        code, out, err = await run_with_timeout(
            args, stdin=stdin, timeout_s=timeout_s + 10, on_timeout=kill_client
        )
        if code == 124:
            code = None
        return self.runner.result(code, out, err)

    async def _destroy(self) -> None:
        proc = await asyncio.create_subprocess_exec(
            self.runner.options.binary,
            "rm",
            "-f",
            self.name,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.wait()
