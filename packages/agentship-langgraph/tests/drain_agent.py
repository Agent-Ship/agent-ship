"""A three-step durable agent for the drain-to-stop tests. Not collected (no ``test_`` prefix).

The scripted model asks for ``step`` once per graph turn until ``STEPS`` results are in, then
answers. It decides from the message history, not a counter, so a resumed run — whose model has
never been called — picks up at the right step. ``FIRINGS`` records every ``step`` that ran;
``ON_STEP`` lets a test act from inside a step (e.g. request a stop while it is in flight).
"""

from __future__ import annotations

from collections.abc import Callable

from agentship.spec import AgentSpec
from agentship.tools import Tool
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel

STEPS = 3
FIRINGS: list[int] = []
ON_STEP: list[Callable[[int], None]] = []


class _StepArgs(BaseModel):
    n: int


async def _step(n: int) -> str:
    FIRINGS.append(n)
    for hook in ON_STEP:
        hook(n)
    return f"step {n} done"


step = Tool("step", "one unit of work", _step, args_schema=_StepArgs)


class StepModel(BaseChatModel):
    """Calls ``step`` until ``STEPS`` results are in since the last human turn, then answers."""

    model: str = "openai/gpt-4o-mini"

    @property
    def _llm_type(self) -> str:
        return "drain-script"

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


def spec(*, durable: bool = True) -> AgentSpec:
    return AgentSpec(
        name="stepper",
        engine="langgraph",
        template="single",
        model="x",
        prompt="Do the steps.",
        tools=["drain_agent:step"],
        durability="checkpoint" if durable else "none",
    )
