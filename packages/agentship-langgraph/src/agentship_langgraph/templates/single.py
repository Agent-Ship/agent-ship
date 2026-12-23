"""The ``single`` template: one model + tools, generated with zero author code.

``template: single`` yields a runnable agent from the YAML/spec alone — the whole
build body is generated here via LangGraph's prebuilt ReAct agent
(``create_react_agent(model, tools, prompt)``). This is the explicit, single-node
ReAct build path made a first-class template, so the simplest useful agent needs no
Python.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langgraph.prebuilt import create_react_agent

from ..memory import select_short_term_messages

if TYPE_CHECKING:
    from agentship.spec import AgentSpec
    from agentship_memory import ShortTermMemory
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.tools import BaseTool
    from langgraph.graph.state import CompiledStateGraph


def build_single(spec: AgentSpec, *, short_term: ShortTermMemory | None = None):
    """Return a ``build_graph(model, tools)`` body for the ``single`` ReAct template."""

    def build_graph(model: BaseChatModel, tools: list[BaseTool]) -> CompiledStateGraph:
        """Build the prebuilt ReAct graph over the model, tools, and skill-augmented prompt."""
        from agentship.a2ui import A2UI_SYSTEM_PROMPT
        from agentship.skills import render_agent_prompt

        prompt = render_agent_prompt(spec.prompt, spec.skills)
        if spec.a2ui:
            prompt = f"{prompt}\n\n{A2UI_SYSTEM_PROMPT}" if prompt else A2UI_SYSTEM_PROMPT
        if short_term is None:
            return create_react_agent(model, tools=tools, prompt=prompt)

        async def _trim(state: dict) -> dict:
            trimmed = await select_short_term_messages(short_term, state["messages"])
            return {"llm_input_messages": trimmed}

        return create_react_agent(model, tools=tools, prompt=prompt, pre_model_hook=_trim)

    return build_graph
