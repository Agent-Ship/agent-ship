"""AgentShip guardrails adapters — best-of-breed checkers behind the core registry.

The kernel ships the guardrail **port**, the **registry** and vendor-free built-ins
(:mod:`agentship.guardrails` in agentship-core). This package ships the adapters that
plug into that registry by entry point — the first is Presidio, the PII analyzer the
whole PII-detection ecosystem itself uses:

* ``presidio_pii`` — NER-grade PII screening (patterns + spaCy), span-level findings,
  redactable. See :mod:`agentship_guardrails.presidio_pii`.

An adapter is a class plus one entry-point line; nothing in the kernel changes when a
new one arrives. That is the registry doing its job (ADR 0012), and this package is
the proof it works for a real vendor rather than only for test doubles.
"""

from __future__ import annotations

from .presidio_pii import PresidioPii, create_analyzer_engine

__all__ = ["PresidioPii", "create_analyzer_engine"]
