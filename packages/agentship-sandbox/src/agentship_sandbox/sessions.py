"""The session lifecycle: one persistent sandbox per conversation, reaped when idle."""

from __future__ import annotations

import asyncio
import time

from .contract import Runner, SandboxSession


class SessionManager:
    """Owns the sessions of one runner, keyed by conversation, with a TTL reaper.

    The runner lives for the compiled agent's lifetime, so its manager does too:
    every turn of one conversation finds the same session.
    """

    def __init__(self, runner: Runner) -> None:
        self.runner = runner
        self.ttl_s = runner.spec.session_ttl_s
        self._sessions: dict[str, tuple[SandboxSession, float]] = {}
        self._reaper: asyncio.Task | None = None

    async def acquire(self, key: str) -> SandboxSession:
        """The session for ``key``, opened on first use and refreshed on every use."""
        entry = self._sessions.get(key)
        if entry is not None:
            self._sessions[key] = (entry[0], time.monotonic())
            return entry[0]
        session = await self.runner.open_session()
        self._sessions[key] = (session, time.monotonic())
        self._ensure_reaper()
        return session

    async def close(self, key: str) -> None:
        """Close one conversation's session, e.g. at conversation end. No-op if absent."""
        entry = self._sessions.pop(key, None)
        if entry is not None:
            await entry[0].close()

    async def close_all(self) -> None:
        """Close every session and stop the reaper."""
        if self._reaper is not None:
            self._reaper.cancel()
            self._reaper = None
        entries = list(self._sessions.values())
        self._sessions.clear()
        for session, _ in entries:
            await session.close()

    def _ensure_reaper(self) -> None:
        if self._reaper is None or self._reaper.done():
            self._reaper = asyncio.create_task(self._reap_loop())

    async def _reap_loop(self) -> None:
        """The crash-safe backstop: idle sessions are closed after ``session_ttl_s``."""
        try:
            while True:
                await asyncio.sleep(min(self.ttl_s / 2, 60.0))
                cutoff = time.monotonic() - self.ttl_s
                stale = [key for key, (_, used) in self._sessions.items() if used < cutoff]
                for key in stale:
                    await self.close(key)
        except asyncio.CancelledError:
            return
