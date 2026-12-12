"""The ``tool_result`` seam: the gate, the guard, and the shared action semantics.

Indirect injection arrives in what tools bring back, not in the user's message — so
this suite proves the three things that make the seam real:

* the **capability gate** rejects a ``tool_result`` check on an engine that does not
  enforce it (echo declares nothing, so it must refuse — a check nobody enforces is
  never silently dropped);
* the **guard** resolves from the spec at build time and applies the *same* actions
  the middleware applies at the other seams — one runner, one meaning for ``block``;
* the **middleware** leaves ``tool_result``-only checks alone at input/output (they
  are engine work) and does not buffer a stream for them.
"""

from __future__ import annotations

import pytest
from agentship import GuardrailViolation, build_agent
from agentship.errors import CapabilityError, SpecError
from agentship.guardrails.runner import resolve_checks, run_stage_checks
from agentship.guardrails.tool_result import ToolResultGuard
from agentship.observability import semconv
from agentship.observability.recorder import RecordingObserver
from agentship.spec import AgentSpec, GuardrailsSpec

EMAIL = "john@example.com"


def _guard(checks: list[dict], **block_fields) -> ToolResultGuard:
    guard = ToolResultGuard.for_spec(GuardrailsSpec(checks=checks, **block_fields))
    assert guard is not None
    return guard


# ---- the capability gate ------------------------------------------------------------------------


def test_an_engine_that_does_not_enforce_the_seam_refuses_the_check():
    """Echo declares no tool_result enforcement: a spec asking for it fails the build.

    The negative half of the capability contract — and the reason the stage vocabulary
    can name ``tool_result`` at all: on an engine that cannot enforce it, the request
    is refused, never dropped.
    """
    spec = AgentSpec(
        name="g",
        engine="echo",
        model="x",
        guardrails=GuardrailsSpec(
            checks=[{"guardrail": "pii_patterns", "stages": ["tool_result"]}]
        ),
    )
    with pytest.raises(CapabilityError, match="tool_result"):
        build_agent(spec)


def test_input_output_checks_need_no_declaration():
    """The middleware's seams are platform-level: echo runs them with no declaration.

    The contrast with the gate test above is the whole design: a seam the platform
    enforces needs nothing declared; a seam an engine enforces is declared and proved.
    """
    agent = build_agent(
        AgentSpec(
            name="g",
            engine="echo",
            model="x",
            guardrails=GuardrailsSpec(checks=[{"guardrail": "pii_patterns", "stages": ["input"]}]),
        )
    )
    assert agent.middlewares  # the guard is wired


# ---- ToolResultGuard.for_spec -------------------------------------------------------------------


def test_for_spec_returns_none_when_no_tool_result_check_is_declared():
    """The common case: no checks, or only input/output checks — the engine wires nothing."""
    assert ToolResultGuard.for_spec(None) is None
    assert ToolResultGuard.for_spec(GuardrailsSpec(checks=[])) is None
    assert (
        ToolResultGuard.for_spec(
            GuardrailsSpec(checks=[{"guardrail": "pii_patterns", "stages": ["input"]}])
        )
        is None
    )


def test_for_spec_resolves_only_the_tool_result_checks():
    """A mixed spec resolves the tool_result subset; the middleware keeps the rest."""
    guard = _guard(
        [
            {"guardrail": "pii_patterns"},  # input+output — not this guard's business
            {"guardrail": "pii_patterns", "stages": ["tool_result"], "action": "redact"},
        ]
    )
    assert guard.active
    assert len(guard._checks) == 1  # noqa: SLF001 — the test is the resolution's witness
    assert guard._checks[0][0].action == "redact"  # noqa: SLF001


def test_resolution_failures_are_build_errors():
    """Unknown name, bad options, unsupported stage — all SpecError, at build time."""
    with pytest.raises(SpecError, match="not registered"):
        ToolResultGuard.for_spec(
            GuardrailsSpec(checks=[{"guardrail": "nope", "stages": ["tool_result"]}])
        )
    with pytest.raises(SpecError, match="rejected its options"):
        ToolResultGuard.for_spec(
            GuardrailsSpec(
                checks=[
                    {
                        "guardrail": "pii_patterns",
                        "stages": ["tool_result"],
                        "options": {"entities": ["passport"]},
                    }
                ]
            )
        )


# ---- the guard's actions -------------------------------------------------------------------------


async def test_block_raises_with_the_seam_and_the_categories():
    """A blocking check fires at ``tool_result`` — categories only, never the content."""
    guard = _guard([{"guardrail": "pii_patterns", "stages": ["tool_result"]}])
    with pytest.raises(GuardrailViolation) as exc_info:
        await guard.apply("fetch_page", f"The contact is {EMAIL}.")
    assert exc_info.value.stage == "tool_result"
    assert exc_info.value.categories == ["pii.email"]
    assert EMAIL not in str(exc_info.value)


async def test_redact_rewrites_and_log_passes():
    """The same actions as the other seams — one runner, one meaning."""
    redacting = _guard(
        [{"guardrail": "pii_patterns", "stages": ["tool_result"], "action": "redact"}]
    )
    out = await redacting.apply("fetch_page", f"The contact is {EMAIL}.")
    assert EMAIL not in out and "[redacted:pii.email]" in out

    logging_guard = _guard(
        [{"guardrail": "pii_patterns", "stages": ["tool_result"], "action": "log"}]
    )
    text = f"The contact is {EMAIL}."
    assert await logging_guard.apply("fetch_page", text) == text  # untouched


async def test_a_broken_check_fails_closed_by_default_and_open_on_request():
    """The runner's fail-closed rule, proven at this seam too."""

    class _Broken:
        name = "broken_tr"

        def __init__(self, *, options): ...

        @property
        def stages(self):
            return frozenset({"tool_result"})

        @property
        def redactable(self):
            return True

        async def check(self, stage, text):
            raise RuntimeError("boom")

    from agentship.guardrails import GUARDRAILS

    GUARDRAILS.register("broken_tr", _Broken)  # type: ignore[arg-type]
    try:
        closed = _guard([{"guardrail": "broken_tr", "stages": ["tool_result"]}])
        with pytest.raises(GuardrailViolation) as exc_info:
            await closed.apply("t", "anything")
        assert exc_info.value.categories == ["check_error.broken_tr"]

        opened = _guard(
            [{"guardrail": "broken_tr", "stages": ["tool_result"]}], on_check_error="allow"
        )
        assert await opened.apply("t", "anything") == "anything"
    finally:
        GUARDRAILS._providers.pop("broken_tr", None)


async def test_the_span_names_the_tool_and_the_decision():
    """``guardrail.tool_result`` carries the tool whose result was checked — a trace
    says *where* the rail fired, and still never the content."""
    observer = RecordingObserver()
    from agentship.observability import current_observer

    guard = _guard([{"guardrail": "pii_patterns", "stages": ["tool_result"], "action": "redact"}])
    token = current_observer.set(observer)
    try:
        await guard.apply("fetch_page", f"The contact is {EMAIL}.")
    finally:
        current_observer.reset(token)
    view = observer.trace_view()
    spans = [s for s in _walk(view.root) if s.name == semconv.SPAN_GUARDRAIL_TOOL_RESULT]
    assert spans, "the tool_result guard span is missing"
    assert spans[0].attrs[semconv.AS_GUARDRAIL_TOOL] == "fetch_page"
    assert spans[0].attrs[semconv.AS_GUARDRAIL_DECISION] == "redact"
    assert EMAIL not in repr([s.attrs for s in _walk(view.root)])


# ---- the middleware leaves the seam to the engine -----------------------------------------------


async def test_a_tool_result_only_check_does_not_touch_input_output_or_buffering():
    """The middleware runs what it can prove; the engine runs the rest. A spec with
    only tool_result checks installs no buffering and rewrites nothing at the seams
    the middleware owns — over an engine that declares the seam."""
    from agentship.engines.base import ENGINES, Engine, EngineCapabilities

    class _Declaring(Engine):
        name = "declaring"
        capabilities = EngineCapabilities(tool_result_guardrails=True)

        def build(self, spec, authored=None):
            return spec

        async def run(self, compiled, text, ctx):
            from agentship.engines.base import Result

            return Result(output=f"echo: {text}")

    ENGINES.register("declaring", _Declaring)
    try:
        spec = AgentSpec(
            name="g",
            engine="declaring",
            model="x",
            guardrails=GuardrailsSpec(
                checks=[{"guardrail": "pii_patterns", "stages": ["tool_result"]}]
            ),
        )
        agent = build_agent(spec)
        mw = agent.middlewares[0]
        assert mw.wants_buffered_output is False  # no output check → no hold
        result = await agent.run(f"write to {EMAIL}", user_id="u")
        assert result.output == f"echo: write to {EMAIL}"  # input seam untouched
    finally:
        ENGINES._providers.pop("declaring", None)


# ---- the shared runner --------------------------------------------------------------------------


async def test_the_runner_and_the_middleware_agree_on_every_action():
    """One runner, one meaning: the middleware's stage run *is* the runner's, so a
    ``block`` at the tool seam and a ``block`` at the input seam cannot drift."""
    from agentship.context import Caller, RunContext, RunMode
    from agentship.guardrails.middleware import GuardrailsMiddleware
    from agentship.spec import GuardrailCheckSpec

    text = f"write to {EMAIL}"
    blocking = resolve_checks([GuardrailCheckSpec.model_validate("pii_patterns")])
    redacting = resolve_checks(
        [GuardrailCheckSpec.model_validate({"guardrail": "pii_patterns", "action": "redact"})]
    )

    # The runner, directly:
    with pytest.raises(GuardrailViolation):
        await run_stage_checks(
            "input", text, blocking, on_check_error="block", span_name=semconv.SPAN_GUARDRAIL_INPUT
        )
    runner_out, runner_decisions = await run_stage_checks(
        "input", text, redacting, on_check_error="block", span_name=semconv.SPAN_GUARDRAIL_INPUT
    )

    # The middleware, over the same checks:
    middleware = GuardrailsMiddleware(
        GuardrailsSpec(checks=[GuardrailCheckSpec.model_validate("pii_patterns")])
    )
    ctx = RunContext(
        caller=Caller(user_id="u"), session_id="s", run_id="r", agent_name="g", mode=RunMode.INVOKE
    )
    ctx.input_text = text
    with pytest.raises(GuardrailViolation) as via_middleware:
        await middleware.on_request(ctx)
    assert via_middleware.value.categories == ["pii.email"]

    middleware_redacting = GuardrailsMiddleware(
        GuardrailsSpec(
            checks=[
                GuardrailCheckSpec.model_validate({"guardrail": "pii_patterns", "action": "redact"})
            ]
        )
    )
    ctx.input_text = text
    await middleware_redacting.on_request(ctx)
    assert ctx.input_text == runner_out  # byte-identical to the runner's rewrite
    # ...and the decisions agree too: the middleware records what the runner returned.
    assert [d["verdict"] for d in runner_decisions] == ["redact"]
    assert ctx.guard_events == runner_decisions


def _walk(span):
    yield span
    for child in getattr(span, "children", []):
        yield from _walk(child)
