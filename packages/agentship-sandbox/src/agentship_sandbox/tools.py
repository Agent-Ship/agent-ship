"""``run_python`` and ``run_shell``: ordinary AgentShip tools whose work happens in a runner."""

from __future__ import annotations

from agentship.spec import SandboxSpec
from agentship.tools import Tool
from pydantic import BaseModel, Field

from .contract import Runner, SandboxSession
from .registry import build_runner
from .sessions import SessionManager


class _PythonArgs(BaseModel):
    code: str = Field(description="A complete Python program. Print what you want to see.")


class _ShellArgs(BaseModel):
    command: str = Field(description="A POSIX shell command line.")


class _WriteFileArgs(BaseModel):
    path: str = Field(description="Path inside the sandbox working directory.")
    content: str = Field(description="The text to write.")


class _ReadFileArgs(BaseModel):
    path: str = Field(description="Path inside the sandbox working directory.")


def _conversation_key(agent: str) -> str:
    """The session key: the tenant/agent/session triple when inside a turn, else per-agent."""
    try:
        from agentship.context import current_run

        return current_run.get().conversation_key
    except LookupError:
        return f"default/{agent}"


def _where(runner: Runner) -> str:
    net = "no network access" if runner.spec.network == "none" else "network access"
    fs = (
        "files persist across the conversation's calls"
        if runner.spec.session
        else "a fresh filesystem on every call (only /tmp is writable)"
    )
    return (
        f"Runs in an isolated {runner.isolation} sandbox with {net}, {fs}, "
        f"and a {runner.spec.timeout_s:g}s timeout."
    )


def sandbox_tools(runner: Runner) -> list[Tool]:
    """The tools ``runner.spec.tools`` names. With network on they count as writes."""

    manager = SessionManager(runner) if runner.spec.session else None

    async def target() -> Runner | SandboxSession:
        if manager is None:
            return runner
        return await manager.acquire(_conversation_key(runner.agent))

    async def run_python(code: str) -> str:
        t = await target()
        return (await t.exec([runner.python, "-I", "-"], stdin=code)).render()

    async def run_shell(command: str) -> str:
        t = await target()
        return (await t.exec(["sh", "-c", command])).render()

    async def write_file(path: str, content: str) -> str:
        session = await manager.acquire(_conversation_key(runner.agent))
        await session.put_file(path, content.encode())
        return f"wrote {len(content)} bytes to {path}"

    async def read_file(path: str) -> str:
        session = await manager.acquire(_conversation_key(runner.agent))
        data = await session.get_file(path)
        try:
            return data.decode()
        except UnicodeDecodeError:
            return f"({len(data)} bytes of binary data, not decodable as text)"

    async def list_files() -> str:
        session = await manager.acquire(_conversation_key(runner.agent))
        files = await session.list_files()
        return "\n".join(files) if files else "(no files)"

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
    available["write_file"] = Tool(
        "write_file",
        "Write a text file into the sandbox working directory, persisting across calls.",
        write_file,
        args_schema=_WriteFileArgs,
        side_effecting=True,
    )
    available["read_file"] = Tool(
        "read_file",
        "Read a text file from the sandbox working directory.",
        read_file,
        args_schema=_ReadFileArgs,
    )
    available["list_files"] = Tool(
        "list_files",
        "List the files in the sandbox working directory.",
        list_files,
    )
    return [available[name] for name in runner.spec.tools]


def bind_tools(spec: SandboxSpec, *, agent: str) -> list[Tool]:
    """What an engine calls for a ``sandbox:`` block: one checked runner, then its tools."""
    return sandbox_tools(build_runner(spec, agent=agent))
