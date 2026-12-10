"""The plugin lookup behind a spec's ``sandbox:`` block; runners live in ``agentship-sandbox``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .spec import SandboxSpec
    from .tools import Tool


def sandbox_tools(spec: SandboxSpec, *, agent: str) -> list[Tool]:
    """Build the runner ``spec`` names and return its ``run_python`` / ``run_shell`` tools."""
    from agentship_sandbox import bind_tools

    return bind_tools(spec, agent=agent)
