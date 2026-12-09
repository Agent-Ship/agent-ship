"""Cooperative stop for a long-running turn — the vendor-free half of "stop and resume later".

A :class:`StopSignal` is how a caller outside the run (a task worker, a SIGTERM handler, an HTTP
``:stop``) asks the run to stop. It does not cancel anything: an engine that supports stopping
subscribes to it and stops at its next safe boundary, after the step that is running has finished
and been checkpointed, then raises :class:`~agentship.errors.RunStopped`. The run is resumed later
with ``agent.resume(session_id=...)`` from that checkpoint.

The signal travels in :data:`current_stop`, a context variable, so neither ``RunnableAgent.run`` nor
the ``Engine`` interface changes shape: the caller sets it around the turn and the engine reads it.
An engine that cannot stop between steps ignores it, and its turn simply runs to the end.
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
