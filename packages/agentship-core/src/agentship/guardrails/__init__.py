"""Guardrails (P07) — content checks at the seams of a turn.

The pillar's shape follows the house rule: a **port** (:class:`Guardrail`), a
**registry** (:data:`GUARDRAILS`, the same entry-point mechanism engines and models
use), vendor-free **built-ins** (:mod:`~agentship.guardrails.builtins`), and the
middleware that runs them (:class:`~agentship.guardrails.middleware.GuardrailsMiddleware`).
The spec block that declares them lives beside the other blocks in
:mod:`agentship.spec` (:class:`~agentship.spec.GuardrailsSpec`).

Three rules this package exists to keep:

* **Fail closed by default.** A check with action ``block`` refuses the turn; a
  guardrail whose own ``check`` raises fails the turn unless the spec explicitly
  says ``on_check_error: allow``. A rail that silently passes what it cannot read
  is not a rail.
* **Findings never carry the matched text.** A :class:`Finding` names the category
  and the span — never the content — because the finding rides on a trace and in an
  error body, and echoing a user's PII or an injection payload back through either
  would defeat the rail it was raised by.
* **Declare, don't fake.** The stage vocabulary is ``input``, ``output`` and
  ``tool_result`` — the three seams the middleware, and a declaring engine, genuinely
  enforce. A stage joins the vocabulary when an engine proves it in conformance, not
  before (ADR 0012); an engine that has not wired a stage refuses a spec naming it
  at build time, rather than silently skipping the check.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

from pydantic import BaseModel

from ..registry import Registry
from ..spec import GuardrailStage

__all__ = [
    "GUARDRAILS",
    "Finding",
    "Guardrail",
    "GuardrailStage",
    "redact_text",
]


class Finding(BaseModel):
    """One thing a guardrail saw that the spec said to care about.

    Deliberately carries **no matched text**: ``category`` and the ``start``/``end``
    span are enough to redact and to audit, and the finding is about to be stamped on
    a trace (or raised into an error body), where the content itself must not land.
    A whole-text finding — a length limit, say — carries ``start=None``/``end=None``
    and therefore cannot be redacted; the middleware escalates such a finding to a
    block rather than pass it through unredacted.
    """

    #: The registered guardrail that raised it.
    guardrail: str
    #: The seam it fired at (``input`` or ``output``).
    stage: GuardrailStage
    #: Names the kind of hit, e.g. ``pii.email``, ``injection.ignore_previous``,
    #: ``custom.internal-codes``, ``length.output``. Stable enough to alert on.
    category: str
    #: Span of the hit in the checked text, when there is one (see class docstring).
    start: int | None = None
    end: int | None = None
    #: Actionable, human-readable — and never containing the matched content.
    message: str = ""


class Guardrail(ABC):
    """A content check: given text at a seam, say what (if anything) is wrong.

    Implementations are registered under :data:`GUARDRAILS` — in code for the
    built-ins, or via the ``agentship.guardrails`` entry-point group for adapters
    (a Presidio PII analyzer, a NeMo rails runtime, a model-based classifier). The
    registry holds the **class**; the middleware instantiates it once per declared
    check at build time with its ``options``, so a guardrail that cannot accept its
    options fails the build rather than the first user's turn.

    ``check`` is async even where the built-ins need no await: the adapters that
    matter next (a model-based classifier, a remote rails service) are, and a port
    that has to change shape when the first real adapter lands is a port that was
    shaped wrong.
    """

    #: Registered name — the string a spec's ``guardrail:`` field names.
    name: ClassVar[str]
    #: The seams this guardrail can check. The middleware refuses a check that
    #: declares a stage the guardrail does not support (build-time, not mid-turn).
    #: The default covers all three shipped seams; a guardrail that checks fewer
    #: (an input-only classifier, say) declares exactly what it runs.
    stages: ClassVar[frozenset[str]] = frozenset({"input", "output", "tool_result"})
    #: Whether findings carry spans and can be rewritten out of the text. ``False``
    #: for whole-text findings (length); a ``redact`` action on such a guardrail
    #: escalates to a block instead of silently passing.
    redactable: ClassVar[bool] = True

    def __init__(self, *, options: Mapping[str, Any]) -> None:
        """Bind the check's declared options. Raise ``ValueError`` on anything unusable."""
        self.options: dict[str, Any] = dict(options)

    @abstractmethod
    async def check(self, stage: GuardrailStage, text: str) -> list[Finding]:
        """Return the findings for ``text`` at ``stage`` — empty when it is clean.

        Must not raise on ordinary content (a miss is an empty list); raising means
        the guardrail itself broke, and the spec's ``on_check_error`` decides what
        happens then.
        """


#: The one registry for guardrail adapters, same mechanism as engines and models:
#: a vendor ships a class plus one ``[project.entry-points]`` line under
#: ``agentship.guardrails`` and it becomes nameable from YAML.
GUARDRAILS: Registry[type[Guardrail]] = Registry("agentship.guardrails", label="guardrail")


def redact_text(text: str, findings: Iterable[Finding]) -> str:
    """Rewrite the spans of ``findings`` out of ``text``, in place of each hit.

    Each redacted span becomes ``[redacted:<category>]`` — the category stays visible
    so a reader (and the trace) can see *what kind* of thing was removed without the
    removed thing coming back through the door. Overlapping hits collapse to the
    outermost-first span, and a partial overlap is absorbed into the marker before
    it (never leaving its tail in the text); spanless findings are skipped here —
    the caller decides what a finding it cannot rewrite means (the middleware blocks
    rather than pass it).
    """
    spans: list[tuple[int, int, str]] = []
    for finding in findings:
        if finding.start is None or finding.end is None:
            continue
        if finding.start < 0 or finding.end > len(text) or finding.start >= finding.end:
            continue  # a bogus span is a guardrail bug; never corrupt the text over it
        spans.append((finding.start, finding.end, finding.category))
    if not spans:
        return text
    spans.sort(key=lambda span: (span[0], -(span[1] - span[0])))
    pieces: list[str] = []
    cursor = 0
    for start, end, category in spans:
        if start < cursor:
            # Overlaps a span already replaced. Its tail (if any) is absorbed into that
            # marker — skipping it outright left the part past ``cursor`` in the text,
            # i.e. a partial overlap leaked the end of the hit unredacted.
            cursor = max(cursor, end)
            continue
        pieces.append(text[cursor:start])
        pieces.append(f"[redacted:{category}]")
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


# The built-ins register themselves on import — a spec naming ``pii_patterns`` works
# the moment the package is installed, with no entry point to discover.
from . import builtins as _builtins  # noqa: E402,F401
