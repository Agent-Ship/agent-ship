"""A slow, multi-step durable agent for the background-task tests — in-process or as a child.

Not collected by pytest (no ``test_`` prefix). The model asks for ``step`` once per turn of the
graph, ``STEPS`` times, then answers; every ``step`` call is recorded, so a test can count which
steps ran and how often. In process, ``GATE`` holds each step open until the test releases it. As
a child process (``python long_agent.py``) it runs a :class:`TaskWorker` over Postgres and hangs
forever inside step ``LONG_HANG_AT`` so a test can ``SIGKILL`` it there.

Environment (child mode): ``AGENT_SESSION_STORE_URI``, ``LONG_DIR`` (firings + ready marker),
``LONG_HANG_AT`` (0 = never hang), ``LONG_TASK`` (the task id to wait for).
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path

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

_DIR = Path(os.environ["LONG_DIR"]) if os.environ.get("LONG_DIR") else None
_HANG_AT = int(os.environ.get("LONG_HANG_AT", "0"))


class _StepArgs(BaseModel):
    n: int


async def _step(n: int) -> str:
    FIRINGS.append(n)
    if _DIR is not None:
        with (_DIR / "firings").open("a") as f:
            f.write(f"{n}\n")
        if n == _HANG_AT:
            (_DIR / "ready").write_text("ready")
            await asyncio.sleep(3600)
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


async def _main() -> None:
    import agentship_langgraph.models as models
    from agentship.runtime import build_agent
    from agentship_service import AgentRegistry
    from agentship_service.background import PostgresTaskStore, TaskWorker

    models.resolve_model = lambda *a, **k: StepModel()
    store = PostgresTaskStore(os.environ["AGENT_SESSION_STORE_URI"])
    worker = TaskWorker(
        store,
        AgentRegistry([build_agent(spec())]),
        lease_seconds=float(os.environ.get("LONG_LEASE", "2")),
        poll_interval=0.1,
    )
    await worker.start()
    task_id = os.environ["LONG_TASK"]
    while (record := await store.get(task_id)) is None or record.status not in (
        "completed",
        "failed",
        "stopped",
    ):
        await asyncio.sleep(0.1)
    await worker.aclose()
    print(json.dumps({"status": record.status, "result": record.result, "error": record.error}))


if __name__ == "__main__":
    asyncio.run(_main())
