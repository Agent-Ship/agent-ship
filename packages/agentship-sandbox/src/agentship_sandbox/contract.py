"""The runner contract: a declared isolation level and one fresh, isolated ``exec`` per call."""

from __future__ import annotations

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
