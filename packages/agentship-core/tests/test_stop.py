"""The cooperative stop seam: a :class:`StopSignal` carried in :data:`current_stop`.

An engine subscribes to the signal and stops at its next safe boundary, so the properties that
matter are the ones an engine relies on: a listener fires exactly once, a late subscriber still
hears a stop that was already asked for, the first reason wins, and the signal is scoped to the
context that set it.
"""

from __future__ import annotations

import asyncio

from agentship.errors import AgentShipError, RunStopped
from agentship.stop import StopSignal, current_stop


def test_a_fresh_signal_is_not_requested() -> None:
    signal = StopSignal()
    assert not signal.requested
    assert signal.reason is None


def test_request_tells_every_listener_once_and_keeps_the_first_reason() -> None:
    signal = StopSignal()
    heard: list[str] = []
    signal.subscribe(heard.append)
    signal.request("shutdown")
    signal.request("stop")
    assert heard == ["shutdown"]
    assert (signal.requested, signal.reason) == (True, "shutdown")


def test_a_listener_that_subscribes_after_the_request_is_told_at_once() -> None:
    """An engine may only subscribe when the turn starts — a stop asked earlier must still land."""
    signal = StopSignal()
    signal.request()
    heard: list[str] = []
    signal.subscribe(heard.append)
    assert heard == ["stop"]


def test_current_stop_is_scoped_to_the_context_that_set_it() -> None:
    """Two turns running concurrently each see only their own signal."""
    assert current_stop.get() is None

    async def turn(signal: StopSignal) -> StopSignal | None:
        current_stop.set(signal)
        await asyncio.sleep(0)
        return current_stop.get()

    async def both() -> list[StopSignal | None]:
        return await asyncio.gather(turn(a), turn(b))

    a, b = StopSignal(), StopSignal()
    assert asyncio.run(both()) == [a, b]
    assert current_stop.get() is None


def test_run_stopped_is_an_agentship_error_that_carries_its_reason() -> None:
    """The service's one handler catches it; the reason says who asked for the stop."""
    exc = RunStopped("stopped at a step boundary", reason="shutdown")
    assert isinstance(exc, AgentShipError)
    assert exc.reason == "shutdown"
    assert "step boundary" in str(exc)
