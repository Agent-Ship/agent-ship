"""The guardrail middleware — where declared checks actually run.

Sits on the ordinary :class:`~agentship.middleware.Middleware` seam, outermost in
the pipeline (``build_agent`` prepends it): input is checked before any other
middleware sees the request, and output after every other middleware has produced
the final result. One ``guardrail.input`` / ``guardrail.output`` span per stage per
turn, carrying the checks that ran, the categories that fired, and the decision —
never the matched text.

The action semantics live in :mod:`agentship.guardrails.runner` — the same runner
the tool wrapper uses at the ``tool_result`` seam — so ``block`` cannot mean one
thing at one seam and another at the next.

The streaming wrinkle, and the honest answer to it: ``RunnableAgent.stream`` has no
``on_response`` — events go out as the engine produces them, so a middleware cannot
rewrite what the client has already seen. An output check therefore declares
:attr:`wants_buffered_output`, and the runtime holds the turn's events until the
aggregate has been checked: clean turns pass through with their original
granularity intact, a redacted turn emits the checked text, and a blocked turn
emits nothing but the error. An agent that declares output guards has asked for the
complete answer to be vetted; the latency cost of that is the price of the claim,
and the docs say so rather than letting it be discovered.

The ``tool_result`` stage is *not* run here — no engine's turn passes through this
middleware at the seam where tools fire. It is engine work: an engine that declares
``tool_result_guardrails`` vets tool results in its tool wrapper via
:class:`~agentship.guardrails.tool_result.ToolResultGuard`, and the capability gate
rejects the check on an engine that does not.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from ..errors import GuardrailViolation
from ..middleware import Middleware
from ..observability import NoOpObserver, SpanKind, current_observer, semconv
from ..spec import GuardrailsSpec
from .runner import resolve_checks, run_stage_checks

if TYPE_CHECKING:
    from ..context import RunContext
    from ..engines.base import Result

logger = logging.getLogger(__name__)


class GuardrailsMiddleware(Middleware):
    """Runs the spec's declared checks at the input and output seams of every turn.

    Built at agent-build time from the spec's ``guardrails:`` block, which is also
    when everything that can fail *does* fail: an unregistered guardrail name, an
    option a guardrail rejects, a stage a guardrail does not support — all build
    errors (``SpecError``), never a first-user surprise. ``agentship verify`` and
    ``serve`` both build every agent, so both catch these before a port binds.
    """

    #: Set for agents whose output checks can block or rewrite: the runtime holds the
    #: stream until the aggregate is checked (see the module docstring).
    wants_buffered_output: bool = False

    def __init__(
        self,
        spec: GuardrailsSpec,
        *,
        amend_history: Callable[[RunContext, str], Awaitable[bool]] | None = None,
    ) -> None:
        """Resolve every declared check against the registry — fail fast, fail loud.

        ``amend_history`` rewrites the conversation's last assistant message (the
        engine's ``amend_conversation``, bound by ``build_agent``). The engine has
        already checkpointed the raw answer by the time the output check runs, so a
        blocked or redacted answer would otherwise stay in history: the client never
        saw it, but the model reads it next turn and can be asked to repeat it.
        """
        self._spec = spec
        self._amend_history = amend_history
        self._checks = resolve_checks(spec.checks)
        # Any output-stage check — block, redact, or log — needs the complete answer
        # before anything reaches the client, so the runtime buffers the stream.
        self.wants_buffered_output = any("output" in entry.stages for entry, _ in self._checks)

    # -- the middleware seam ---------------------------------------------------------

    async def on_request(self, ctx: RunContext) -> None:
        """Check the caller's input; redact it in place or block the turn."""
        ctx.input_text = await self._apply_stage("input", ctx.input_text, ctx)

    async def on_response(self, ctx: RunContext, result: Result) -> Result:
        """Check the agent's output; rewrite it, block the turn, or pass it through.

        A non-text output (a structured model, a dict, ``None``) cannot be content-
        checked — the span says ``skipped`` rather than passing silently, and the
        turn is not failed: the engine produced a result this middleware cannot
        read, which is a coverage gap to see, not an attack to block.
        """
        output = result.output
        if not isinstance(output, str):
            if any("output" in entry.stages for entry, _ in self._checks):
                observer = current_observer.get() or NoOpObserver()
                with observer.span(
                    semconv.SPAN_GUARDRAIL_OUTPUT,
                    SpanKind.INTERNAL,
                    {
                        semconv.AS_GUARDRAIL_CHECKS: [entry.guardrail for entry, _ in self._checks],
                        semconv.AS_GUARDRAIL_DECISION: "skipped",
                    },
                ):
                    logger.warning(
                        "agent %s: output guardrails declared but the turn's output is %s, "
                        "not text — checks skipped",
                        ctx.agent_name,
                        type(output).__name__,
                    )
            return result
        try:
            checked = await self._apply_stage("output", output, ctx)
        except GuardrailViolation as exc:
            # The answer is withheld from the client — and must be withheld from the
            # history the next turn reads, or "repeat that" walks straight past the rail.
            await self._correct_history(
                ctx, f"[answer withheld by guardrail: {', '.join(exc.categories)}]"
            )
            raise
        if checked != output:
            result.output = checked
            await self._correct_history(ctx, checked)
        return result

    async def _correct_history(self, ctx: RunContext, text: str) -> None:
        """Make the stored answer match what the client got. Fail-open: never breaks a turn."""
        if self._amend_history is None:
            return
        try:
            await self._amend_history(ctx, text)
        except Exception:  # noqa: BLE001 — history correction must never break a turn
            logger.warning(
                "agent %s: could not correct history after an output guardrail fired",
                ctx.agent_name,
                exc_info=True,
            )

    # -- the stage machinery ---------------------------------------------------------

    async def _apply_stage(self, stage: str, text: str, ctx: RunContext) -> str:
        """Delegate to the shared runner — the action semantics live in one place."""
        span_name = (
            semconv.SPAN_GUARDRAIL_INPUT if stage == "input" else semconv.SPAN_GUARDRAIL_OUTPUT
        )
        text, decisions = await run_stage_checks(
            stage,
            text,
            self._checks,
            on_check_error=self._spec.on_check_error,
            span_name=span_name,
        )
        # The decisions ride the turn's context so ``RunnableAgent.stream`` can
        # surface them as ``guard`` events ahead of the answer — a client watching
        # the stream can see the rail ran and what it decided. ``run()`` never
        # drains the list: a decision with no stream to surface on lives on the
        # trace span. A ``block`` appends nothing (it raised; the error channel
        # already carries it).
        ctx.guard_events.extend(decisions)
        return text
