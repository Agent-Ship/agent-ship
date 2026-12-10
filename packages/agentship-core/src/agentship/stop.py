"""Cooperative stop: a :class:`StopSignal` in :data:`current_stop` asks a turn to stop.

A supporting engine stops at its next step boundary and raises ``RunStopped``; others ignore it.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar


class StopSignal:
    """A one-way "please stop" flag with listeners. Requesting it twice keeps the first reason."""

    def __init__(self) -> None:
        """Start un-requested, with no listeners."""
        self._reason: str | None = None
        self._listeners: list[Callable[[str], None]] = []

    @property
    def requested(self) -> bool:
        """Whether a stop has been asked for."""
        return self._reason is not None

    @property
    def reason(self) -> str | None:
        """Why the stop was asked for (``"stop"``, ``"shutdown"``, …), or ``None``."""
        return self._reason

    def request(self, reason: str = "stop") -> None:
        """Ask the run to stop at its next safe boundary and tell every listener."""
        if self._reason is not None:
            return
        self._reason = reason
        for listener in list(self._listeners):
            listener(reason)

    def subscribe(self, listener: Callable[[str], None]) -> None:
        """Call ``listener(reason)`` when a stop is requested — at once if it already was."""
        self._listeners.append(listener)
        if self._reason is not None:
            listener(self._reason)


#: The stop signal of the turn running in this context, or ``None`` when nobody can stop it.
current_stop: ContextVar[StopSignal | None] = ContextVar("agentship_current_stop", default=None)
