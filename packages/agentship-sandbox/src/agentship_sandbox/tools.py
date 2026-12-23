"""``run_python`` and ``run_shell``: ordinary AgentShip tools whose work happens in a runner."""

from __future__ import annotations

from agentship.spec import SandboxSpec
from agentship.tools import Tool
from pydantic import BaseModel, Field

from .contract import Runner
from .registry import build_runner


class _PythonArgs(BaseModel):
    code: str = Field(description="A complete Python program. Print what you want to see.")


class _ShellArgs(BaseModel):
    command: str = Field(description="A POSIX shell command line.")


def _where(runner: Runner) -> str:
    net = "no network access" if runner.spec.network == "none" else "network access"
    return (
        f"Runs in an isolated {runner.isolation} sandbox with {net}, a fresh filesystem on every "
        f"call (only /tmp is writable), and a {runner.spec.timeout_s:g}s timeout."
    )


def sandbox_tools(runner: Runner) -> list[Tool]:
    """The tools ``runner.spec.tools`` names. With network on they count as writes."""

    async def run_python(code: str) -> str:
        return (await runner.run_python(code)).render()

    async def run_shell(command: str) -> str:
        return (await runner.run_shell(command)).render()

    writes = runner.spec.network != "none"
    available = {
        "run_python": Tool(
            "run_python",
            f"Execute Python code; return its exit code, stdout and stderr. {_where(runner)}",
            run_python,
            args_schema=_PythonArgs,
            side_effecting=writes,
        ),
        "run_shell": Tool(
            "run_shell",
            f"Execute a shell command; return its exit code, stdout and stderr. {_where(runner)}",
            run_shell,
            args_schema=_ShellArgs,
            side_effecting=writes,
        ),
    }
    return [available[name] for name in runner.spec.tools]


def bind_tools(spec: SandboxSpec, *, agent: str) -> list[Tool]:
    """What an engine calls for a ``sandbox:`` block: one checked runner, then its tools."""
    return sandbox_tools(build_runner(spec, agent=agent))
