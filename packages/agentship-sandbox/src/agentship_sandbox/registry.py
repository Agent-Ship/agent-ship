"""Runner plugins (the ``agentship.sandbox_runners`` group) and the check run before any is used."""

from __future__ import annotations

from agentship.errors import CapabilityError, SpecError
from agentship.registry import Registry
from agentship.spec import ISOLATION_LEVELS, SandboxSpec
from pydantic import ValidationError

from .contract import Runner

RUNNERS: Registry[type[Runner]] = Registry("agentship.sandbox_runners", label="sandbox runner")


def build_runner(spec: SandboxSpec, *, agent: str = "agent") -> Runner:
    """Build ``spec.runner``; refuse one weaker than ``spec.isolation`` or network-leaky."""
    runner_cls = RUNNERS.get(spec.runner)
    if runner_cls is None:
        raise SpecError(
            f"no sandbox runner registered as {spec.runner!r} (installed: {RUNNERS.names()}) "
            f"— install the package that provides it"
        )
    try:
        runner = runner_cls(spec, agent=agent)
    except ValidationError as exc:
        raise SpecError(f"sandbox runner {spec.runner!r} rejects its options: {exc}") from exc
    if ISOLATION_LEVELS.index(runner.isolation) < ISOLATION_LEVELS.index(spec.isolation):
        raise CapabilityError(
            f"agent {agent!r} requires sandbox isolation {spec.isolation!r}, but runner "
            f"{spec.runner!r} as configured provides only {runner.isolation!r}"
        )
    if spec.session and not runner.supports_sessions:
        raise CapabilityError(
            f"agent {agent!r} requires sandbox sessions, but runner {spec.runner!r} "
            f"cannot keep an environment alive across calls"
        )
    if spec.network == "none" and not runner.blocks_network:
        raise CapabilityError(
            f"sandbox runner {spec.runner!r} cannot cut network access — "
            f"set network: bridge to accept that, or use a runner that can"
        )
    return runner
