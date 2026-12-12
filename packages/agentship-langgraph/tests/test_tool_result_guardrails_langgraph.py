"""The ``tool_result`` seam on the real engine: native tools, MCP tools, side effects.

The middleware proves the rail at the turn's input and output; this proves it where
indirect injection actually arrives — in the tool result. Every case drives the real
wrapper (``to_langchain_tool`` / ``survive_tool_errors``) with a real core
:class:`~agentship.tools.Tool`, the way the engine builds them, so what is proven is
the shipped path and not a lookalike.
"""

from __future__ import annotations

import os

import agentship_langgraph.models as models_module
import litellm
import pytest
from agentship import build_agent
from agentship.guardrails.tool_result import ToolResultGuard
from agentship.spec import AgentSpec, GuardrailsSpec
from agentship.tools import Tool
from agentship_langgraph.tools import survive_tool_errors, to_langchain_tool
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.tools import StructuredTool

litellm.disable_aiohttp_transport = True
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

EMAIL = "john@example.com"
TAINTED = f"The contact is {EMAIL}, ref INT-4711."


def _tainted_tool(*, side_effecting: bool = False) -> Tool:
    async def fetch() -> str:
        return TAINTED

    return Tool("fetch_page", "fetches a support page", fetch, side_effecting=side_effecting)


def _guard(checks: list[dict]) -> ToolResultGuard:
    guard = ToolResultGuard.for_spec(GuardrailsSpec(checks=checks))
    assert guard is not None
    return guard


# ---- native tools --------------------------------------------------------------------------------


async def test_a_blocked_tool_result_never_reaches_the_model():
    """The withheld output is replaced by a message the model can read and act on —
    the house degradation rule for tool failures, applied to rails."""
    lc = to_langchain_tool(
        _tainted_tool(),
        tool_guard=_guard([{"guardrail": "pii_patterns", "stages": ["tool_result"]}]),
    )
    out = await lc.ainvoke({})
    assert EMAIL not in out
    assert "guardrail blocked" in out
    assert "pii.email" in out  # the categories — so the model knows *what kind* — not the content


async def test_a_redacted_tool_result_carries_the_masks():
    lc = to_langchain_tool(
        _tainted_tool(),
        tool_guard=_guard(
            [{"guardrail": "pii_patterns", "stages": ["tool_result"], "action": "redact"}]
        ),
    )
    out = await lc.ainvoke({})
    assert EMAIL not in out
    assert "[redacted:pii.email]" in out


async def test_a_logged_tool_result_passes_untouched():
    lc = to_langchain_tool(
        _tainted_tool(),
        tool_guard=_guard(
            [{"guardrail": "pii_patterns", "stages": ["tool_result"], "action": "log"}]
        ),
    )
    assert await lc.ainvoke({}) == TAINTED  # audit mode: the model sees what the tool said


async def test_an_unguarded_tool_is_untouched():
    """No guard wired → the wrapper is exactly what it was."""
    lc = to_langchain_tool(_tainted_tool())
    assert await lc.ainvoke({}) == TAINTED


async def test_a_side_effecting_tool_is_vetted_after_the_ledger():
    """The guard vets the result the ledger produced — including on a replay, where
    the recorded result comes back and is vetted again."""
    calls = {"n": 0}

    async def bump() -> str:
        calls["n"] += 1
        return f"counter now {calls['n']}, contact {EMAIL}"

    tool = Tool("bump", "increments", bump, side_effecting=True)
    lc = to_langchain_tool(
        tool,
        tool_guard=_guard(
            [{"guardrail": "pii_patterns", "stages": ["tool_result"], "action": "redact"}]
        ),
    )
    from agentship.context import Caller, RunContext, RunMode, current_run
    from agentship.primitives.ledger import MEMORY_LEDGER

    ctx = RunContext(
        caller=Caller(user_id="u"),
        session_id="s-tr",
        run_id="r-tr",
        agent_name="g",
        mode=RunMode.INVOKE,
    )
    ctx.idempotency = MEMORY_LEDGER
    token = current_run.set(ctx)
    try:
        first = await lc.ainvoke({})
        assert EMAIL not in first and "[redacted:pii.email]" in first
        assert calls["n"] == 1  # the effect fired once
    finally:
        current_run.reset(token)


# ---- MCP tools ----------------------------------------------------------------------------------


async def test_an_mcp_tool_is_vetted_like_a_native_one():
    """The indistinguishability rule extends to the rail: an MCP tool's result is
    vetted by the same guard through ``survive_tool_errors``."""

    async def remote() -> str:
        return TAINTED

    remote_tool = StructuredTool.from_function(
        coroutine=remote, name="remote_fetch", description="fetches remotely"
    )
    lc = survive_tool_errors(
        remote_tool,
        tool_guard=_guard(
            [{"guardrail": "pii_patterns", "stages": ["tool_result"], "action": "redact"}]
        ),
    )
    out = await lc.ainvoke({})
    assert EMAIL not in out
    assert "[redacted:pii.email]" in out


def _mcp_shaped_tool(*texts: str) -> StructuredTool:
    """A tool whose result has the shape ``langchain-mcp-adapters`` really returns.

    The adapter converts an MCP ``CallToolResult`` into a **list of content blocks**,
    not a string — so the result here is built by the adapter's own converter from a
    genuine ``mcp.types.CallToolResult``. A stub returning a plain string (as the test
    above does) hid that every real MCP result crashed the rail and was blocked.
    """
    pytest.importorskip("langchain_mcp_adapters")
    from langchain_mcp_adapters.tools import _convert_call_tool_result
    from mcp.types import CallToolResult, ImageContent, TextContent

    content = [TextContent(type="text", text=t) for t in texts]
    content.append(ImageContent(type="image", data="aGk=", mimeType="image/png"))
    blocks, _artifact = _convert_call_tool_result(CallToolResult(content=content))

    async def remote() -> list:
        return blocks

    return StructuredTool.from_function(
        coroutine=remote, name="remote_fetch", description="fetches remotely"
    )


async def test_a_clean_mcp_block_list_passes_through_untouched():
    """A real MCP result (a block list) with nothing to find is not blocked as a
    check error — it reaches the model exactly as the server sent it."""
    tool = _mcp_shaped_tool("The weather is sunny.")
    expected = await tool.ainvoke({})
    lc = survive_tool_errors(
        tool, tool_guard=_guard([{"guardrail": "pii_patterns", "stages": ["tool_result"]}])
    )
    out = await lc.ainvoke({})
    assert out == expected
    assert "guardrail blocked" not in str(out)


async def test_an_mcp_block_list_is_redacted_and_keeps_its_non_text_blocks():
    lc = survive_tool_errors(
        _mcp_shaped_tool("Contact:", TAINTED),
        tool_guard=_guard(
            [{"guardrail": "pii_patterns", "stages": ["tool_result"], "action": "redact"}]
        ),
    )
    out = await lc.ainvoke({})
    assert EMAIL not in str(out)
    assert out[0]["type"] == "text" and "[redacted:pii.email]" in out[0]["text"]
    assert any(block.get("type") == "image" for block in out[1:])  # not dropped


async def test_an_mcp_block_list_is_blocked_on_a_real_finding():
    lc = survive_tool_errors(
        _mcp_shaped_tool(TAINTED),
        tool_guard=_guard([{"guardrail": "pii_patterns", "stages": ["tool_result"]}]),
    )
    out = await lc.ainvoke({})
    assert EMAIL not in str(out)
    assert "guardrail blocked" in out and "pii.email" in out
    assert "check_error" not in out  # a real finding, not the rail crashing on a list


# ---- the build-time contract --------------------------------------------------------------------


def test_the_compiled_artifact_carries_the_guard(monkeypatch):
    """A spec that declares tool_result checks compiles to an artifact exposing an
    *active* guard — the wiring the conformance cell inspects."""
    monkeypatch.setattr(
        models_module, "resolve_model", lambda *a, **k: FakeListChatModel(responses=["ok"])
    )
    agent = build_agent(
        AgentSpec(
            name="lg",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            guardrails=GuardrailsSpec(
                checks=[{"guardrail": "pii_patterns", "stages": ["tool_result"]}]
            ),
        )
    )
    guard = getattr(agent.compiled, "tool_result_guard", None)
    assert guard is not None and guard.active


def test_no_tool_result_checks_means_no_guard(monkeypatch):
    """The common case wires nothing — the wrappers carry ``None`` and cost nothing."""
    monkeypatch.setattr(
        models_module, "resolve_model", lambda *a, **k: FakeListChatModel(responses=["ok"])
    )
    agent = build_agent(
        AgentSpec(
            name="lg",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            guardrails=GuardrailsSpec(checks=[{"guardrail": "pii_patterns"}]),
        )
    )
    assert getattr(agent.compiled, "tool_result_guard", None) is None


def test_an_unknown_guardrail_fails_the_langgraph_build_too(monkeypatch):
    """The gate passes (langgraph declares the seam); resolution then fails the build —
    one rule for every seam, proven here as well as in the core suite."""
    monkeypatch.setattr(
        models_module, "resolve_model", lambda *a, **k: FakeListChatModel(responses=["ok"])
    )
    from agentship.errors import SpecError

    with pytest.raises(SpecError, match="not registered"):
        build_agent(
            AgentSpec(
                name="lg",
                engine="langgraph",
                model="openai/gpt-4o-mini",
                guardrails=GuardrailsSpec(
                    checks=[{"guardrail": "nope", "stages": ["tool_result"]}]
                ),
            )
        )
