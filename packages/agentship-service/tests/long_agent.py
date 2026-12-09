"""A slow, multi-step durable agent for the background-task tests.

Not collected by pytest (no ``test_`` prefix). The model asks for ``step`` once per turn of the
graph, ``STEPS`` times, then answers; every ``step`` call is recorded, so a test can count which
steps ran and how often. ``GATE`` holds each step open until the test releases it.
"""

from __future__ import annotations

import asyncio
import threading

from agentship.spec import AgentSpec
from agentship.tools import Tool
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel

STEPS = 3
#: Every ``step`` call, in order — the in-process record of what actually ran.
FIRINGS: list[int] = []
#: Held clear to keep a step running; set to let steps finish.
GATE = threading.Event()
GATE.set()


class _StepArgs(BaseModel):
    n: int


async def _step(n: int) -> str:
    FIRINGS.append(n)
    while not GATE.is_set():
        await asyncio.sleep(0.01)
    return f"step {n} done"


step = Tool("step", "one slow unit of work", _step, args_schema=_StepArgs)


class StepModel(BaseChatModel):
    """Calls ``step`` until ``STEPS`` results are in, then answers — decided from the history.

    From the history, not a counter, because a resumed run (possibly in a new process) has a
    model that has never been called and must still pick up at the right step.
    """

    model: str = "openai/gpt-4o-mini"

    @property
    def _llm_type(self) -> str:
        return "long-script"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        done = [m.content for m in messages[last_human:] if isinstance(m, ToolMessage)]
        if len(done) < STEPS:
            n = len(done) + 1
            reply = AIMessage(
                content="", tool_calls=[{"name": "step", "args": {"n": n}, "id": f"call_{n}"}]
            )
        else:
            reply = AIMessage(content="final: " + " | ".join(done))
        return ChatResult(generations=[ChatGeneration(message=reply)])


def spec(name: str = "worker", *, durable: bool = True) -> AgentSpec:
    """The slow agent's spec; ``durable=False`` builds the same agent without crash recovery."""
    return AgentSpec(
        name=name,
        engine="langgraph",
        template="single",
        model="x",
        prompt="Do the steps.",
        tools=["long_agent:step"],
        durability="checkpoint" if durable else "none",
    )
