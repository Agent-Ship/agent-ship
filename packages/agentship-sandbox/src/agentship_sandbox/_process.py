"""Run one child process with a timeout; shared by the runners that drive a local binary."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any


async def run_with_timeout(
    argv: list[str],
    *,
    stdin: str,
    timeout_s: float,
    on_timeout: Callable[[asyncio.subprocess.Process], Awaitable[None]],
    **kwargs: Any,
) -> tuple[int | None, bytes, bytes]:
    """Return ``(exit code, stdout, stderr)``; the code is ``None`` after a timeout."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **kwargs,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin.encode()), timeout=timeout_s)
    except TimeoutError:
        await on_timeout(proc)
        out, err = await proc.communicate()
        return None, out, err
    return proc.returncode, out, err
