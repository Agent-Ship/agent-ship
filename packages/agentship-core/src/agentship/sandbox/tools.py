"""The tools a sandboxed agent calls: ``run_python`` and ``run_shell``, bound to its sandbox.

They are ordinary :class:`~agentship.tools.Tool`\\ s, so the engine converts, guards and traces
them like any other tool — the only difference is that the work happens in the sandbox.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..tools import Tool
from .base import Sandbox


class _PythonArgs(BaseModel):
    code: str = Field(description="A complete Python program. Print what you want to see.")


class _ShellArgs(BaseModel):
    command: str = Field(description="A POSIX shell command line.")


def _where(sandbox: Sandbox) -> str:
    """One clause telling the model what the sandbox can and cannot reach."""
    net = "no network access" if sandbox.spec.network == "none" else "network access"
    return (
        f"Runs in an isolated {sandbox.isolation} sandbox with {net}, a fresh filesystem on every "
        f"call (only /tmp is writable), and a {sandbox.spec.timeout_s:g}s timeout."
    )


def sandbox_tools(sandbox: Sandbox) -> list[Tool]:
    """The tools ``sandbox.spec.tools`` names, each executing in ``sandbox``."""

    async def run_python(code: str) -> str:
        return (await sandbox.run_python(code)).render()

    async def run_shell(command: str) -> str:
        return (await sandbox.run_shell(command)).render()

    # A sandbox with network access can change the world outside it, so its calls are writes:
    # they go through the exactly-once ledger and, with confirm_writes, human approval.
    writes = sandbox.spec.network != "none"
    available = {
        "run_python": Tool(
            "run_python",
            f"Execute Python code and return its exit code, stdout and stderr. {_where(sandbox)}",
            run_python,
            args_schema=_PythonArgs,
            side_effecting=writes,
        ),
        "run_shell": Tool(
            "run_shell",
            f"Execute a shell command and return its exit code, stdout and stderr. "
            f"{_where(sandbox)}",
            run_shell,
            args_schema=_ShellArgs,
            side_effecting=writes,
        ),
    }
    return [available[name] for name in sandbox.spec.tools]
