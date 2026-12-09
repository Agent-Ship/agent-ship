"""The :class:`Sandbox` seam, its result type, the registry, and the isolation gate.

A backend states the isolation it actually provides (:attr:`Sandbox.isolation`). The spec states
the minimum it will accept (``sandbox.isolation``). :func:`build_sandbox` refuses to hand an agent
a sandbox weaker than it asked for — the same *declare, don't fake* rule the engine capability
gate applies, so ``isolation: gvisor`` can never quietly run in a plain container.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from ..errors import CapabilityError, SpecError
from ..registry import Registry

if TYPE_CHECKING:
    from ..spec import SandboxSpec

#: Isolation levels, weakest first. ``process`` is a child process on the agent's host (no
#: isolation); ``container`` shares the host kernel behind namespaces and seccomp; ``gvisor``
#: interposes a user-space kernel (``runsc``); ``microvm`` gives each sandbox its own kernel
#: (Kata / Firecracker).
ISOLATION_LEVELS: tuple[str, ...] = ("process", "container", "gvisor", "microvm")


def isolation_rank(level: str) -> int:
    """The position of ``level`` in :data:`ISOLATION_LEVELS` (higher is stronger)."""
    try:
        return ISOLATION_LEVELS.index(level)
    except ValueError as exc:
        raise SpecError(
            f"unknown sandbox isolation {level!r} — use one of {list(ISOLATION_LEVELS)}"
        ) from exc


@dataclass(frozen=True)
class ExecResult:
    """What one execution produced: exit code, captured output, and whether it hit the timeout.

    ``exit_code`` is ``None`` when the process was killed for running past its timeout.
    ``stdout``/``stderr`` are already capped at the spec's ``max_output_bytes``.
    """

    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False

    def render(self) -> str:
        """The text the model reads back as the tool's result."""
        status = "timed out (killed)" if self.timed_out else f"exit code {self.exit_code}"
        parts = [status]
        if self.stdout:
            parts.append(f"stdout:\n{self.stdout}")
        if self.stderr:
            parts.append(f"stderr:\n{self.stderr}")
        if self.truncated:
            parts.append("(output truncated)")
        return "\n".join(parts)


class Sandbox(ABC):
    """An isolated place to run code. One instance per agent; each call gets a fresh environment.

    A backend implements :meth:`exec` (run ``argv`` with ``stdin``) and declares the isolation it
    provides. ``run_python`` and ``run_shell`` are expressed in terms of ``exec`` so every backend
    supports both without extra code.
    """

    #: The registry name of the backend (``docker``, ``subprocess``, …).
    backend: ClassVar[str]

    def __init__(self, spec: SandboxSpec, *, agent: str = "agent") -> None:
        """Bind the spec this sandbox enforces and the agent it belongs to (used in labels)."""
        self.spec = spec
        self.agent = agent

    @property
    @abstractmethod
    def isolation(self) -> str:
        """The isolation level this sandbox really provides — one of :data:`ISOLATION_LEVELS`."""

    @abstractmethod
    async def exec(self, argv: list[str], *, stdin: str = "") -> ExecResult:
        """Run ``argv`` in a fresh isolated environment, feeding ``stdin``; never raise on failure.

        A non-zero exit, a timeout, or output past the cap is reported in the :class:`ExecResult`.
        Only a sandbox that cannot be started at all (no Docker daemon, runtime missing) raises.
        """

    async def run_python(self, code: str) -> ExecResult:
        """Execute ``code`` with the sandbox's Python interpreter, isolated mode (``-I``)."""
        return await self.exec([self.spec.python, "-I", "-"], stdin=code)

    async def run_shell(self, command: str) -> ExecResult:
        """Execute ``command`` with ``sh -c``."""
        return await self.exec(["sh", "-c", command])

    def _cap(self, data: bytes) -> tuple[str, bool]:
        """Decode ``data`` capped at ``max_output_bytes``; return the text and if it was cut."""
        limit = self.spec.max_output_bytes
        truncated = len(data) > limit
        return data[:limit].decode("utf-8", errors="replace"), truncated


#: Sandbox backends by name, discoverable via the ``agentship.sandboxes`` entry-point group — the
#: Kubernetes (agent-sandbox CRD) backend plugs in here without a core edit.
SANDBOXES: Registry[Callable[..., Sandbox]] = Registry("agentship.sandboxes", label="sandbox")


def build_sandbox(spec: SandboxSpec, *, agent: str = "agent") -> Sandbox:
    """Construct the sandbox ``spec`` asks for, refusing one weaker than ``spec.isolation``.

    Raises :class:`~agentship.errors.SpecError` for an unknown backend and
    :class:`~agentship.errors.CapabilityError` when the backend, as configured, provides less
    isolation than the spec demands (e.g. ``docker`` with the ``runc`` runtime under
    ``isolation: gvisor``).
    """
    factory = SANDBOXES.get(spec.backend)
    if factory is None:
        raise SpecError(
            f"no sandbox backend registered as {spec.backend!r} — use one of "
            f"{sorted(SANDBOXES.names())} or install the package that provides it"
        )
    sandbox = factory(spec, agent=agent)
    if isolation_rank(sandbox.isolation) < isolation_rank(spec.isolation):
        raise CapabilityError(
            f"agent {agent!r} requires sandbox isolation {spec.isolation!r}, but backend "
            f"{spec.backend!r} as configured provides only {sandbox.isolation!r} — use a stronger "
            f"backend/runtime (e.g. docker with runtime: runsc) or lower sandbox.isolation"
        )
    return sandbox


def _register_builtins() -> None:
    """Register the two shipped backends (imported here to avoid an import cycle)."""
    from .docker import DockerSandbox
    from .subprocess import SubprocessSandbox

    SANDBOXES.register("docker", DockerSandbox)
    SANDBOXES.register("subprocess", SubprocessSandbox)


_register_builtins()
