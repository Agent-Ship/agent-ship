"""The ``subprocess`` backend: a local child process. Development and offline tests only.

It isolates nothing — the code runs as the agent's own user, on the agent's host, with its
network — so it declares ``isolation = "process"`` and :func:`~agentship.sandbox.build_sandbox`
only hands it to a spec that says ``isolation: process``. What it does give: a throwaway working
directory, an empty environment (no inherited API keys), a CPU/memory rlimit, and a hard timeout.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import resource
import sys
import tempfile
from typing import ClassVar

from .base import ExecResult, Sandbox


class SubprocessSandbox(Sandbox):
    """Run each call as a child process in a fresh temporary directory, with no inherited env."""

    backend: ClassVar[str] = "subprocess"

    @property
    def isolation(self) -> str:
        """A child process on the same host: ``process``."""
        return "process"

    def _limits(self) -> None:
        """``preexec_fn``: cap CPU seconds and address space so runaway code cannot eat the host."""
        cpu = max(1, int(self.spec.timeout_s) + 1)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        memory = self.spec.memory_bytes
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))

    async def exec(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        """Run ``argv`` in a temp dir with an empty environment; kill it at the timeout."""
        if argv and argv[0] == self.spec.python and self.spec.python == "python":
            argv = [sys.executable, *argv[1:]]
        with tempfile.TemporaryDirectory(prefix="agentship-sbx-") as workdir:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=workdir,
                env={"PATH": os.defpath, "HOME": workdir, "PYTHONDONTWRITEBYTECODE": "1"},
                preexec_fn=self._limits,
                start_new_session=True,
            )
            try:
                out, err = await asyncio.wait_for(
                    proc.communicate(stdin.encode()), timeout=self.spec.timeout_s
                )
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, 9)
                out, err = await proc.communicate()
                stdout, cut_out = self._cap(out)
                stderr, cut_err = self._cap(err)
                return ExecResult(
                    None, stdout, stderr, timed_out=True, truncated=cut_out or cut_err
                )
        stdout, cut_out = self._cap(out)
        stderr, cut_err = self._cap(err)
        return ExecResult(proc.returncode, stdout, stderr, truncated=cut_out or cut_err)
