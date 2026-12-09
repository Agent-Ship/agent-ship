"""A requested :class:`~agentship.stop.StopSignal` stops a LangGraph turn at a step boundary.

The engine bridges the signal to LangGraph's ``RunControl.request_drain``: the superstep in flight
finishes and is checkpointed, then ``GraphDrained`` becomes ``RunStopped``. What a long-running
agent needs from that is checked by counting the steps that ran — a stop asked for mid-step lets
that step finish but starts no other, and resuming by session runs only what is left.
"""

from __future__ import annotations

import uuid

import agentship_langgraph.models as models
import drain_agent
import pytest
from agentship.context import Caller
from agentship.errors import RunStopped
from agentship.runtime import build_agent
from agentship.stop import StopSignal, current_stop

_CALLER = Caller(user_id="u", tenant_id="t")


@pytest.fixture(autouse=True)
def _scripted(monkeypatch):
    monkeypatch.setattr(models, "resolve_model", lambda *a, **k: drain_agent.StepModel())
    drain_agent.FIRINGS.clear()
    drain_agent.ON_STEP.clear()
    yield
    drain_agent.ON_STEP.clear()


async def _run_under(signal: StopSignal, agent, session: str):
    token = current_stop.set(signal)
    try:
        return await agent.run("go", caller=_CALLER, session_id=session)
    finally:
        current_stop.reset(token)


async def test_a_stop_asked_mid_step_lets_that_step_finish_and_starts_no_other() -> None:
    agent = build_agent(drain_agent.spec())
    session = uuid.uuid4().hex
    signal = StopSignal()
    drain_agent.ON_STEP.append(lambda n: signal.request("stop") if n == 2 else None)

    with pytest.raises(RunStopped) as stopped:
        await _run_under(signal, agent, session)

    assert stopped.value.reason == "stop"
    assert drain_agent.FIRINGS == [1, 2]
    result = await agent.resume(caller=_CALLER, session_id=session)
    assert result.output == "final: step 1 done | step 2 done | step 3 done"
    assert drain_agent.FIRINGS == [1, 2, 3], "a step that finished before the stop ran again"


async def test_a_stop_asked_before_the_turn_stops_it_at_the_first_boundary() -> None:
    agent = build_agent(drain_agent.spec())
    session = uuid.uuid4().hex
    signal = StopSignal()
    signal.request("shutdown")

    with pytest.raises(RunStopped) as stopped:
        await _run_under(signal, agent, session)

    assert stopped.value.reason == "shutdown"
    assert len(drain_agent.FIRINGS) < drain_agent.STEPS
    result = await agent.resume(caller=_CALLER, session_id=session)
    assert result.output.startswith("final:")
    assert drain_agent.FIRINGS == [1, 2, 3]


async def test_without_a_signal_the_turn_runs_to_the_end() -> None:
    """No ``current_stop`` set → no ``RunControl`` passed → the turn is unchanged."""
    agent = build_agent(drain_agent.spec())
    result = await agent.run("go", caller=_CALLER, session_id=uuid.uuid4().hex)
    assert result.output == "final: step 1 done | step 2 done | step 3 done"
