"""The tool-result guard — the ``tool_result`` seam, pre-resolved for engine wrappers.

Indirect injection does not arrive in the user's message; it arrives in what the
tools bring back — a scraped page, a ticket, an email — and rides into the model's
context through the tool result. The middleware cannot see that seam (no engine's
turn passes through it where tools fire), so enforcement is engine work: an engine
that declares ``tool_result_guardrails`` builds one of these from the spec and hands
it to its tool wrapper, which vets every result string before the model sees it.

The action semantics are the shared runner's — ``block`` raises
:class:`~agentship.errors.GuardrailViolation` (categories only, never content),
``redact`` rewrites the spans out, ``log`` records and passes — so a tool result is
held to exactly the rules the user's input and the agent's answer are held to. What
the wrapper *does* with a block is the engine's call: the langgraph engine degrades
to a model-readable refusal (the house rule for tool failures — one bad tool should
not crash the turn), because the model can still recover from "that output was
withheld" far better than from a poisoned result it never knew was poisoned.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..observability import semconv
from .runner import resolve_checks, run_stage_checks

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..spec import GuardrailCheckSpec, GuardrailsSpec
    from . import Guardrail


class ToolResultGuard:
    """The spec's ``tool_result``-stage checks, resolved once at build time.

    ``for_spec`` returns ``None`` when the spec declares no ``tool_result`` checks —
    the common case, and the reason the engine's tool wrappers carry an optional
    guard rather than a no-op one. An engine builds one per agent and exposes it on
    the compiled artifact (``tool_result_guard``), which is also what the conformance
    cell inspects: a declaring engine that built no active guard is caught there.
    """

    def __init__(
        self,
        checks: Sequence[tuple[GuardrailCheckSpec, Guardrail]],
        *,
        on_check_error: str = "block",
    ) -> None:
        self._checks = list(checks)
        self._on_check_error = on_check_error

    @classmethod
    def for_spec(cls, guardrails: GuardrailsSpec | None) -> ToolResultGuard | None:
        """Resolve the spec's ``tool_result`` checks — ``None`` when there are none.

        Resolution failures (unknown name, rejected options, unsupported stage) raise
        :class:`~agentship.errors.SpecError` at build time, exactly as the
        middleware's resolution does — one rule for every seam.
        """
        if guardrails is None:
            return None
        declared = [entry for entry in guardrails.checks if "tool_result" in entry.stages]
        if not declared:
            return None
        return cls(
            resolve_checks(declared),
            on_check_error=guardrails.on_check_error,
        )

    @property
    def active(self) -> bool:
        """Whether any check is actually wired (the conformance cell's build-time contract)."""
        return bool(self._checks)

    async def apply(self, tool_name: str, text: str) -> str:
        """Vet one tool's result string; return the text the model may see.

        Raises :class:`~agentship.errors.GuardrailViolation` on a ``block`` firing —
        the wrapper decides how to degrade. The ``guardrail.tool_result`` span names
        the tool whose result was checked, so a trace says *where* the rail fired,
        not just that it did.
        """
        text, _decisions = await run_stage_checks(
            "tool_result",
            text,
            self._checks,
            on_check_error=self._on_check_error,
            span_name=semconv.SPAN_GUARDRAIL_TOOL_RESULT,
            span_attrs={semconv.AS_GUARDRAIL_TOOL: tool_name},
        )
        # The per-check decisions are discarded here on purpose: stream events are a
        # middleware/runtime concern, and this wrapper runs inside the engine, where
        # there is no stream to surface them on. The trace span carries them.
        return text
