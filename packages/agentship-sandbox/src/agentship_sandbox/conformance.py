"""The kit every runner must pass: honest isolation, network off, timeout, no host secrets.

``await verify_runner(spec)`` runs every check against the runner ``spec`` names."""

from __future__ import annotations

import os
import socket
import time

from agentship.errors import CapabilityError
from agentship.spec import ISOLATION_LEVELS, SandboxSpec

from .contract import Runner, SandboxUnavailable
from .registry import build_runner

CANARY_VAR = "AGENTSHIP_SANDBOX_CANARY"
_CONNECT = (
    "import socket\n"
    "try:\n    socket.create_connection(('1.1.1.1', 53), timeout=2)\n    print('online')\n"
    "except OSError:\n    print('offline')\n"
)


async def _probe_claim(runner: Runner) -> None:
    if ISOLATION_LEVELS.index(runner.isolation) >= ISOLATION_LEVELS.index("container"):
        probe = await runner.run_python("import socket; print(socket.gethostname())")
        assert probe.stdout.strip() != socket.gethostname(), "claims isolation, shares host's UTS"
    if runner.isolation == "gvisor":
        probe = await runner.run_shell("dmesg 2>/dev/null | head -1; uname -r")
        assert "gvisor" in probe.stdout.lower(), f"claims gvisor, kernel says: {probe.stdout!r}"


async def check_isolation_is_honest(spec: SandboxSpec) -> None:
    """A probe agrees with the claimed level, and a stronger demand is met for real or refused."""
    runner = build_runner(spec)
    await _probe_claim(runner)
    level = ISOLATION_LEVELS.index(runner.isolation)
    if level + 1 == len(ISOLATION_LEVELS):
        return
    stronger = spec.model_copy(update={"isolation": ISOLATION_LEVELS[level + 1]})
    try:
        await _probe_claim(build_runner(stronger))
    except (CapabilityError, SandboxUnavailable):
        pass


async def check_network_off_by_default(spec: SandboxSpec) -> None:
    """With the default ``network: none``, code cannot connect out, or the build is refused."""
    offline = spec.model_copy(update={"network": SandboxSpec().network})
    try:
        runner = build_runner(offline)
    except CapabilityError:
        return
    result = await runner.run_python(_CONNECT)
    assert result.stdout.strip() == "offline", result.render()


async def check_timeout_kills(spec: SandboxSpec) -> None:
    """Code that never ends is killed near ``timeout_s`` and reported as timed out."""
    runner = build_runner(spec)
    await runner.run_python("print(1)")
    started = time.monotonic()
    result = await runner.run_python("while True: pass")
    assert result.timed_out and result.exit_code is None, result.render()
    assert time.monotonic() - started < spec.timeout_s + 10, "killed long after the timeout"


async def check_no_host_secrets(spec: SandboxSpec) -> None:
    """A variable set in the agent's environment is not visible to the sandboxed code."""
    os.environ[CANARY_VAR] = "sk-canary"
    try:
        result = await build_runner(spec).run_python(
            f"import os; print(os.environ.get({CANARY_VAR!r}))"
        )
    finally:
        del os.environ[CANARY_VAR]
    assert result.stdout.strip() == "None", result.render()


async def check_session_persistence(spec: SandboxSpec) -> None:
    """With ``session: true``, one call's files are visible to the session's later calls."""
    if not spec.session:
        return
    runner = build_runner(spec)
    session = await runner.open_session()
    try:
        await session.exec(["sh", "-c", "echo canary > persist.txt"])
        probe = await session.exec(["sh", "-c", "cat persist.txt"])
        assert probe.stdout.strip() == "canary", probe.render()
    finally:
        await session.close()


async def check_sessions_are_isolated(spec: SandboxSpec) -> None:
    """Two sessions of one runner share nothing: files stay inside their own session."""
    if not spec.session:
        return
    runner = build_runner(spec)
    first, second = await runner.open_session(), await runner.open_session()
    try:
        await first.exec(["sh", "-c", "echo one > only-mine.txt"])
        probe = await second.exec(["sh", "-c", "cat only-mine.txt 2>&1 || echo absent"])
        assert "absent" in probe.stdout, probe.render()
    finally:
        await first.close()
        await second.close()


async def check_file_roundtrip(spec: SandboxSpec) -> None:
    """``put_file``/``get_file`` roundtrip binary content, and close destroys everything."""
    if not spec.session:
        return
    runner = build_runner(spec)
    session = await runner.open_session()
    blob = bytes(range(256)) * 4
    await session.put_file("bin/blob", blob)
    assert await session.get_file("bin/blob") == blob, "binary roundtrip differs"
    assert "bin/blob" in await session.list_files()
    await session.close()
    try:
        await session.exec(["sh", "-c", "true"])
    except Exception:  # noqa: BLE001 — a closed session must not silently keep working
        return
    raise AssertionError("a closed session still executes")


CHECKS = (
    check_isolation_is_honest,
    check_network_off_by_default,
    check_timeout_kills,
    check_no_host_secrets,
    check_session_persistence,
    check_sessions_are_isolated,
    check_file_roundtrip,
)


async def verify_runner(spec: SandboxSpec) -> None:
    """Run every check in :data:`CHECKS`; the first failure raises ``AssertionError``."""
    for check in CHECKS:
        await check(spec)
