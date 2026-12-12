"""The stage runner — resolution and action semantics, shared by every seam.

The guardrail actions (block / redact / log, the fail-closed check-error rule, the
escalation of unredactable findings, the span that records the decision) live here
*once*, so the middleware that wraps the turn and the tool wrapper that vets tool
results cannot drift into meaning ``block`` differently at two seams. This is the
same discipline the conformance grid applies to capabilities: one definition, proved
in one place.

Two entry points:

* :func:`resolve_checks` — turn declared checks into live guardrail instances at
  build time (unknown name, rejected options, unsupported stage: all fail here, so
  ``verify`` and ``serve`` catch them before a port binds);
* :func:`run_stage_checks` — run the checks declared for one seam over the text,
  return the text after any ``redact`` rewrites **plus one decision per check that
  ran** (``{stage, verdict, validator}`` — the shape the ``guard`` stream event
  carries), raising :class:`~agentship.errors.GuardrailViolation` on the first
  ``block``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ..errors import GuardrailViolation, SpecError
from ..observability import NoOpObserver, SpanKind, current_observer, semconv
from . import GUARDRAILS, Finding, Guardrail, redact_text

if TYPE_CHECKING:
    from ..spec import GuardrailCheckSpec

logger = logging.getLogger(__name__)

__all__ = ["resolve_checks", "run_stage_checks"]


def _observer():
    """The ambient observer, or a no-op one — a seam called outside a run (tests,
    future callers) must not turn a coverage note into an ``AttributeError``."""
    return current_observer.get() or NoOpObserver()


def resolve_check(entry: GuardrailCheckSpec) -> tuple[GuardrailCheckSpec, Guardrail]:
    """Resolve one declared check against the registry — the build-time failure point.

    Raises :class:`~agentship.errors.SpecError` on an unregistered name (the message
    lists what *is* registered), on options the guardrail rejects, and on a stage the
    guardrail does not support — a check declared at a seam it cannot run is a typo,
    and typos fail the build, never the first user's turn.

    Stages the author did **not** write (the bare ``- injection_heuristics`` form) are
    defaults, not a typo: they narrow to the ones the guardrail supports, so an
    input-only check named bare runs at input instead of failing the build. Returns
    the (possibly narrowed) entry alongside the instance.
    """
    provider = GUARDRAILS.get(entry.guardrail)
    if provider is None:
        raise SpecError(
            f"guardrail {entry.guardrail!r} is not registered — available: {GUARDRAILS.names()}"
        )
    try:
        instance = provider(options=entry.options)
    except (TypeError, ValueError) as exc:
        raise SpecError(f"guardrail {entry.guardrail!r} rejected its options: {exc}") from exc
    if "stages" not in entry.model_fields_set:
        narrowed = [stage for stage in entry.stages if stage in instance.stages]
        if narrowed and narrowed != entry.stages:
            entry = entry.model_copy(update={"stages": narrowed})
    unsupported = [stage for stage in entry.stages if stage not in instance.stages]
    if unsupported:
        raise SpecError(
            f"guardrail {entry.guardrail!r} does not support stage(s) {unsupported} — "
            f"it checks: {sorted(instance.stages)}"
        )
    return entry, instance


def resolve_checks(
    checks: Sequence[GuardrailCheckSpec],
) -> list[tuple[GuardrailCheckSpec, Guardrail]]:
    """Resolve every declared check, in declaration order."""
    return [resolve_check(entry) for entry in checks]


async def run_stage_checks(
    stage: str,
    text: str,
    checks: Sequence[tuple[GuardrailCheckSpec, Guardrail]],
    *,
    on_check_error: str,
    span_name: str,
    span_attrs: Mapping[str, Any] | None = None,
) -> tuple[str, list[dict]]:
    """Run the checks declared for ``stage``, in declaration order; return the text.

    The text returned is the input after any ``redact`` rewrites — a ``redact`` sees
    what the previous check left behind. ``block`` raises
    :class:`~agentship.errors.GuardrailViolation` (categories only, never content)
    at the first firing check; ``log`` records on the span and never changes the
    text. A check whose own ``guardrail.check`` raises is decided by ``on_check_error``:
    ``block`` fails the turn closed (the default, chained and never swallowed),
    ``allow`` logs and continues — the honest choice only when the rail is advisory.

    One ``span_name`` span is opened for the whole stage, carrying the checks that
    ran, the categories that fired, and the decision — ``pass`` included, so "the
    rail ran and found nothing" is distinguishable from "the rail never ran".

    The second return value is one decision per check that ran at this seam —
    ``{"stage": stage, "verdict": ..., "validator": <guardrail name>}`` with
    ``verdict`` in ``pass`` / ``log`` / ``redact`` / ``check_error``. The middleware
    records these on the turn's context so ``RunnableAgent.stream`` can surface them
    as ``guard`` events — a client watching the stream can see the rail ran and what
    it decided, instead of guessing. A ``block`` appends nothing: it raises, and the
    error channel already carries it. The tool-result seam discards the decisions
    (trace-only there, for now — stream events are a middleware/runtime concern, and
    the tool wrapper runs inside the engine).
    """
    declared = [(entry, gr) for entry, gr in checks if stage in entry.stages]
    if not declared:
        return text, []
    attrs: dict[str, Any] = {
        semconv.AS_GUARDRAIL_CHECKS: [entry.guardrail for entry, _ in declared]
    }
    if span_attrs:
        attrs.update(span_attrs)
    observer = _observer()
    fired: list[Finding] = []
    decision = "pass"
    decisions: list[dict] = []
    with observer.span(span_name, SpanKind.INTERNAL, attrs) as span:
        for entry, guardrail in declared:
            try:
                findings = await guardrail.check(stage, text)
            except Exception as exc:  # noqa: BLE001 — a broken guardrail must not crash
                # the turn *silently*: on_check_error decides, and the default is
                # the same fail-closed rule the ledger applies to a missing table.
                if on_check_error == "block":
                    span.set_attribute(semconv.AS_GUARDRAIL_DECISION, "block")
                    span.set_attribute(
                        semconv.AS_GUARDRAIL_FINDINGS, [f"check_error.{entry.guardrail}"]
                    )
                    raise GuardrailViolation(
                        stage,
                        [f"check_error.{entry.guardrail}"],
                        guardrail=entry.guardrail,
                    ) from exc
                logger.warning(
                    "guardrail %r check failed at the %s stage (allowed by on_check_error): %s: %s",
                    entry.guardrail,
                    stage,
                    type(exc).__name__,
                    exc,
                )
                decisions.append(
                    {"stage": stage, "verdict": "check_error", "validator": entry.guardrail}
                )
                continue
            if not findings:
                decisions.append({"stage": stage, "verdict": "pass", "validator": entry.guardrail})
                continue
            fired.extend(findings)
            if entry.action == "log":
                decision = "log" if decision == "pass" else decision
                decisions.append({"stage": stage, "verdict": "log", "validator": entry.guardrail})
                continue
            if entry.action == "redact":
                unredactable = [f for f in findings if f.start is None or f.end is None]
                if unredactable or not guardrail.redactable:
                    # What fired cannot be rewritten out of the text (a length
                    # ceiling, a whole-text verdict). Passing it through unredacted
                    # would be the rail lying; escalate to a block instead.
                    span.set_attribute(semconv.AS_GUARDRAIL_DECISION, "block")
                    span.set_attribute(
                        semconv.AS_GUARDRAIL_FINDINGS, [f.category for f in findings]
                    )
                    raise GuardrailViolation(
                        stage, [f.category for f in findings], guardrail=entry.guardrail
                    )
                text = redact_text(text, findings)
                decision = "redact"
                span.set_attribute(semconv.AS_GUARDRAIL_REDACTED, True)
                decisions.append(
                    {"stage": stage, "verdict": "redact", "validator": entry.guardrail}
                )
                continue
            # action == "block"
            span.set_attribute(semconv.AS_GUARDRAIL_DECISION, "block")
            span.set_attribute(semconv.AS_GUARDRAIL_FINDINGS, [f.category for f in findings])
            raise GuardrailViolation(
                stage, [f.category for f in findings], guardrail=entry.guardrail
            )
        span.set_attribute(semconv.AS_GUARDRAIL_DECISION, decision)
        span.set_attribute(semconv.AS_GUARDRAIL_FINDINGS, [f.category for f in fired])
    return text, decisions
