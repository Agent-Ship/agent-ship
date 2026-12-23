"""``subprocess``: a child process on the agent's host. Isolates nothing; offline tests only."""

from __future__ import annotations

import contextlib
import os
import resource
import signal
import sys
import tempfile

from agentship.spec import IsolationLevel

from .._process import run_with_timeout
from ..contract import ExecResult, Runner, SandboxSession


class SubprocessRunner(Runner):
    """Fresh temp dir and empty environment per call, with CPU/memory rlimits and a hard timeout."""

    blocks_network = False
    supports_sessions = True

    @property
    def isolation(self) -> IsolationLevel:
        return "process"

    @property
    def python(self) -> str:
        return sys.executable

    def _limit_resources(self) -> None:
        cpu = max(1, int(self.spec.timeout_s) + 1)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        memory = self.spec.memory_bytes
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))

    async def exec(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        async def kill_group(proc) -> None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)

        with tempfile.TemporaryDirectory(prefix="agentship-sbx-") as workdir:
            code, out, err = await run_with_timeout(
                argv,
                stdin=stdin,
                timeout_s=self.spec.timeout_s,
                on_timeout=kill_group,
                cwd=workdir,
                env={"PATH": os.defpath, "HOME": workdir, "PYTHONDONTWRITEBYTECODE": "1"},
                preexec_fn=self._limit_resources,
                start_new_session=True,
            )
        return self.result(code, out, err)

    async def open_session(self) -> SubprocessSession:
        """A session is a persistent temp dir; file tools see exactly its contents."""
        return SubprocessSession(self)


class SubprocessSession(SandboxSession):
    """Files live under ``<tempdir>/work``; ``close`` removes the whole temp dir."""

    def __init__(self, runner: SubprocessRunner) -> None:
        super().__init__(runner.spec)
        self.runner = runner
        self._dir = tempfile.TemporaryDirectory(prefix="agentship-sbx-session-")
        self.workdir = os.path.join(self._dir.name, "work")
        os.makedirs(self.workdir)

    async def _exec(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        async def kill_group(proc) -> None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)

        code, out, err = await run_with_timeout(
            argv,
            stdin=stdin,
            timeout_s=self.spec.timeout_s,
            on_timeout=kill_group,
            cwd=self.workdir,
            env={"PATH": os.defpath, "HOME": self.workdir, "PYTHONDONTWRITEBYTECODE": "1"},
            preexec_fn=self.runner._limit_resources,
            start_new_session=True,
        )
        return self.runner.result(code, out, err)

    async def _destroy(self) -> None:
        self._dir.cleanup()
