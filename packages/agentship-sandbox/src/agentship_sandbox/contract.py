"""The runner contract: a declared isolation level, one isolated ``exec``, optional sessions."""

from __future__ import annotations

import posixpath
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from agentship.errors import AgentShipError
from agentship.spec import IsolationLevel, SandboxSpec
from pydantic import BaseModel, ConfigDict


class SandboxUnavailable(AgentShipError):
    """This host cannot start the sandbox (e.g. no Docker daemon or gVisor runtime)."""


class NoOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class ExecResult:
    """One call's outcome. ``exit_code`` is ``None`` when the call was killed at the timeout."""

    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False

    def render(self) -> str:
        """The text the model reads back as the tool result."""
        parts = ["timed out (killed)" if self.timed_out else f"exit code {self.exit_code}"]
        if self.stdout:
            parts.append(f"stdout:\n{self.stdout}")
        if self.stderr:
            parts.append(f"stderr:\n{self.stderr}")
        if self.truncated:
            parts.append("(output truncated)")
        return "\n".join(parts)


class Runner(ABC):
    """Runs code in a fresh, isolated environment per call. A plugin subclasses this."""

    #: The runner's ``options:`` schema; the default accepts none.
    Options: ClassVar[type[BaseModel]] = NoOptions
    #: ``False`` for a runner that cannot cut network access, so ``network: none`` is refused.
    blocks_network: ClassVar[bool] = True
    #: ``True`` when the runner can keep one environment alive across a conversation.
    supports_sessions: ClassVar[bool] = False

    def __init__(self, spec: SandboxSpec, *, agent: str = "agent") -> None:
        self.spec = spec
        self.agent = agent
        self.options = self.Options.model_validate(spec.options)

    @property
    @abstractmethod
    def isolation(self) -> IsolationLevel:
        """The isolation this runner really provides, as configured."""

    @abstractmethod
    async def exec(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        """Run ``argv`` once. Failures go in the result; raise only :class:`SandboxUnavailable`."""

    async def open_session(self) -> SandboxSession:
        """Open a persistent environment. Runners without sessions never get here."""
        raise SandboxUnavailable(f"runner does not support sessions: {type(self).__name__}")

    @property
    def python(self) -> str:
        return "python"

    async def run_python(self, code: str) -> ExecResult:
        return await self.exec([self.python, "-I", "-"], stdin=code)

    async def run_shell(self, command: str) -> ExecResult:
        return await self.exec(["sh", "-c", command])

    def result(self, code: int | None, out: bytes, err: bytes) -> ExecResult:
        """Cap both streams at ``max_output_bytes``; a ``None`` code means a timeout."""
        limit = self.spec.max_output_bytes
        return ExecResult(
            exit_code=code,
            stdout=out[:limit].decode("utf-8", errors="replace"),
            stderr=err[:limit].decode("utf-8", errors="replace"),
            timed_out=code is None,
            truncated=len(out) > limit or len(err) > limit,
        )


def _clean_path(workdir: str, path: str) -> str:
    """Resolve ``path`` inside ``workdir``; reject absolute escapes and ``..`` traversal."""
    rel = path.lstrip("/")
    full = posixpath.normpath(posixpath.join(workdir, rel))
    if full != workdir and not full.startswith(workdir + "/"):
        raise ValueError(f"session path escapes its workdir: {path!r}")
    return full


class SandboxSession(ABC):
    """One persistent sandboxed environment. Files persist across :meth:`exec` calls.

    File transfer is implemented once here on top of ``exec``: base64 in and out, so
    runners only implement ``exec`` and ``close``. Content is untrusted either way:
    capped at the spec's ``max_file_bytes`` and never executed on the host.
    """

    workdir: str = "/work"

    def __init__(self, spec: SandboxSpec) -> None:
        self.spec = spec
        self._closed = False

    async def exec(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        """Run ``argv`` in the session's environment, under the spec's timeout."""
        if self._closed:
            raise OSError("sandbox session is closed")
        return await self._exec(argv, stdin=stdin)

    @abstractmethod
    async def _exec(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        """The runner's exec; callers go through :meth:`exec` for the closed guard."""

    async def close(self) -> None:
        """Destroy the environment and everything in it. Idempotent."""
        if self._closed:
            return
        self._closed = True
        await self._destroy()

    @abstractmethod
    async def _destroy(self) -> None:
        """The runner's teardown; callers go through :meth:`close` for idempotence."""

    def _path(self, path: str) -> str:
        return _clean_path(self.workdir, path)

    async def _run_or_raise(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        result = await self.exec(argv, stdin=stdin)
        if result.exit_code != 0:
            raise OSError(f"session file operation failed: {result.render()}")
        return result

    async def put_file(self, path: str, data: bytes) -> None:
        """Write ``data`` at ``path`` inside the workdir, creating parent directories."""
        if len(data) > self.spec.max_file_bytes:
            raise ValueError(f"file exceeds max_file_bytes ({len(data)} bytes)")
        import base64

        full = self._path(path)
        await self._run_or_raise(["mkdir", "-p", posixpath.dirname(full)])
        encoded = base64.b64encode(data).decode()
        await self._run_or_raise(
            ["sh", "-c", 'base64 -d | tee "$1" >/dev/null', "sh", full], stdin=encoded
        )

    async def get_file(self, path: str) -> bytes:
        """Read the file at ``path`` as raw bytes. Never execute or trust the content."""
        import base64

        full = self._path(path)
        result = await self._run_or_raise(["base64", full])
        data = base64.b64decode("".join(result.stdout.split()))
        if len(data) > self.spec.max_file_bytes:
            raise ValueError(f"file exceeds max_file_bytes ({len(data)} bytes)")
        return data

    async def list_files(self) -> list[str]:
        """The files under the workdir, as workdir-relative paths."""
        result = await self._run_or_raise(
            ["sh", "-c", f"cd {self.workdir} 2>/dev/null && find . -type f | sort"]
        )
        return [line[2:] for line in result.stdout.splitlines() if line.startswith("./")]
