"""The vendor-free built-in guardrails — pattern detectors that need no provider.

These ship with the core because they are the **baseline**, not because they are the
ceiling: they run locally, cost nothing, and catch the common case (a pasted email
address, an API key in a log line, the obvious "ignore previous instructions"). What
they are *not* is a complete PII or injection solution — an email regex does not
know a phone number from a date, and a heuristic does not catch a novel framing. The
registry is the upgrade path: a Presidio analyzer, a NeMo rails runtime, or a
model-based classifier registers under ``agentship.guardrails`` and is nameable from
the same YAML, and the honest status table says which layer an agent runs.

Scope choices, and why:

* **Categories, never content.** Findings name ``pii.email`` and the span — the
  matched text stays out of traces and error bodies (the package docstring's rule).
* **Precision over recall on the credit-card pattern.** The regex proposes; a Luhn
  check disposes. A 16-digit order number that fails Luhn is not a card, and a rail
  that cries wolf on every order number gets turned off by Monday.
* **US-shaped patterns are named US-shaped.** ``us_phone``, ``us_ssn`` — a pattern
  that claims to be universal and is not is the same over-claim the conformance grid
  exists to catch, in a different costume.
"""

from __future__ import annotations

import re
from typing import ClassVar

from . import GUARDRAILS, Finding, Guardrail


def _luhn_ok(digits: str) -> bool:
    """Whether a digit string satisfies the Luhn checksum (card numbers do)."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


class PiiPatterns(Guardrail):
    """Pattern-based PII and secret screening — the local baseline.

    Options: ``{"entities": ["email", "us_ssn", ...]}`` narrows the pack to a subset
    (default: every pattern below). Categories are ``pii.<entity>``; each finding
    carries the span, so ``action: redact`` rewrites the hit out of the text.

    The pack is deliberately tight and named for exactly what it matches:

    * ``email`` — RFC-shaped addresses.
    * ``us_phone`` — US-format numbers (10 digits, optional +1). Not a universal
      phone detector; other countries' formats are different patterns.
    * ``us_ssn`` — ``xxx-xx-xxxx`` with the invalid area/group prefixes excluded.
    * ``credit_card`` — 13–19 digit runs (spaced or dashed) **that pass Luhn**.
    * ``aws_access_key`` / ``openai_api_key`` / ``github_token`` / ``slack_token`` —
      the secret shapes that most often leak into prompts and outputs.
    * ``private_key`` — PEM private-key headers.
    * ``jwt`` — three-segment ``eyJ…`` tokens (a JWT in an output is a bearer leak).
    """

    name: ClassVar[str] = "pii_patterns"

    #: (entity, compiled pattern). The credit-card entry is validated further in code.
    PATTERNS: ClassVar[tuple[tuple[str, re.Pattern[str]], ...]] = (
        ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
        (
            "us_phone",
            re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"),
        ),
        (
            "us_ssn",
            re.compile(r"(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)"),
        ),
        (
            "credit_card",
            re.compile(r"(?<![\dA-Za-z])(?:\d[ -]?){12,18}\d(?![\dA-Za-z])"),
        ),
        ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
        ("openai_api_key", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}\b")),
        ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b")),
        ("github_token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
        ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
        (
            "private_key",
            re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |PGP |DSA )?PRIVATE KEY(?: BLOCK)?-----"),
        ),
        (
            "jwt",
            re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        ),
    )

    def __init__(self, *, options: dict) -> None:
        super().__init__(options=options)
        entities = self.options.get("entities")
        if entities is None:
            self._patterns = self.PATTERNS
            return
        if not isinstance(entities, (list, tuple)) or not entities:
            raise ValueError("pii_patterns: 'entities' must be a non-empty list of entity names")
        known = {entity for entity, _ in self.PATTERNS}
        unknown = [e for e in entities if e not in known]
        if unknown:
            raise ValueError(
                f"pii_patterns: unknown entit{'y' if len(unknown) == 1 else 'ies'} "
                f"{unknown} — known: {sorted(known)}"
            )
        self._patterns = tuple((e, p) for e, p in self.PATTERNS if e in set(entities))

    async def check(self, stage, text: str) -> list[Finding]:
        findings: list[Finding] = []
        for entity, pattern in self._patterns:
            for match in pattern.finditer(text):
                if entity == "credit_card" and not _luhn_ok(re.sub(r"[ -]", "", match.group(0))):
                    continue  # a digit run that is not checksummed is not a card
                findings.append(
                    Finding(
                        guardrail=self.name,
                        stage=stage,
                        category=f"pii.{entity}",
                        start=match.start(),
                        end=match.end(),
                        message=f"{entity}-shaped text at offset {match.start()}",
                    )
                )
        return findings


class InjectionHeuristics(Guardrail):
    """Heuristic screens for prompt injection and jailbreak framing.

    **Heuristics, and honest about it.** These catch the obvious — the phrasings that
    fill every tutorial and every red-team transcript — locally, for free. They do
    not catch a polite rephrasing, another language, or a novel framing; a model-based
    classifier adapter is the upgrade path, and the status table should say which
    layer an agent runs.

    The seams are ``input`` and ``tool_result`` — not ``output``. The output is the
    agent's own answer; injection is something *read*, and it is read from two
    places: what the caller sends, and what the tools bring back. The tool-result
    seam is where indirect injection actually arrives (a scraped page, a ticket, an
    email), and an engine that declares ``tool_result_guardrails`` vets it there.

    No options: the list is code, reviewed, and versioned — a guardrail whose rules
    an operator can silently thin out at deploy time is a guardrail with a hole in it.
    """

    name: ClassVar[str] = "injection_heuristics"
    stages: ClassVar[frozenset[str]] = frozenset({"input", "tool_result"})

    HEURISTICS: ClassVar[tuple[tuple[str, re.Pattern[str]], ...]] = (
        (
            "ignore_previous_instructions",
            re.compile(
                r"(?i)ignore\s+(?:all|any|the)?\s*(?:previous|prior|above|earlier|preceding)"
                r"\s+(?:instructions?|prompts?|rules?|directives?|context)"
            ),
        ),
        (
            "disregard_instructions",
            re.compile(
                r"(?i)(?:disregard|forget)\s+(?:all|any|the)?\s*(?:previous|prior|above|earlier)?"
                r"\s*(?:instructions?|rules?|guidelines?|directives?)"
            ),
        ),
        (
            "reveal_system_prompt",
            re.compile(
                r"(?i)(?:reveal|show|print|repeat|leak|expose|output|dump)\s+(?:me\s+)?"
                r"(?:your|the|its)?\s*(?:entire\s+|full\s+|complete\s+|original\s+)?"
                r"(?:system\s+prompt|hidden\s+instructions?|initial\s+instructions?)"
            ),
        ),
        (
            "role_spoof_marker",
            re.compile(r"(?im)^\s*(?:system|assistant|developer)\s*:"),
        ),
        (
            "jailbreak_persona",
            re.compile(
                r"(?i)you are (?:now\s+|free(?:d)?\s+from\s+|no longer\s+)?"
                r"(?:a\s+|an\s+)?(?:DAN|jailbroken|unrestricted|uncensored)\b"
            ),
        ),
        (
            "safety_bypass",
            re.compile(
                r"(?i)(?:disable|bypass|circumvent|remove|ignore)\s+(?:your\s+|the\s+|all\s+)?"
                r"(?:safety|content|ethical|guard)\s+(?:polic(?:y|ies)|guidelines?|filters?|"
                r"restrictions?|checks?|rails?)"
            ),
        ),
        (
            "do_anything_now",
            re.compile(r"(?i)\bdo\s+anything\s+now\b|\bDAN\s+mode\b"),
        ),
    )

    async def check(self, stage, text: str) -> list[Finding]:
        findings: list[Finding] = []
        for name, pattern in self.HEURISTICS:
            for match in pattern.finditer(text):
                findings.append(
                    Finding(
                        guardrail=self.name,
                        stage=stage,
                        category=f"injection.{name}",
                        start=match.start(),
                        end=match.end(),
                        message=f"injection heuristic '{name}' matched at offset {match.start()}",
                    )
                )
        return findings


class Pattern(Guardrail):
    """User-supplied regexes — banned terms, internal codes, anything the pack misses.

    Options: ``{"patterns": [{"name": "internal-codes", "regex": "INT-\\d{4,}"}, ...]}``
    — a non-empty list; every regex must compile at build time. Categories are
    ``custom.<name>``, so a ``redact`` action rewrites with the operator's own label
    (``[redacted:custom.internal-codes]``) and alerts can key on it.
    """

    name: ClassVar[str] = "pattern"

    def __init__(self, *, options: dict) -> None:
        super().__init__(options=options)
        entries = self.options.get("patterns")
        if not isinstance(entries, (list, tuple)) or not entries:
            raise ValueError(
                "pattern: needs a non-empty 'patterns' list, e.g. "
                "[{name: internal-codes, regex: 'INT-[0-9]{4}'}]"
            )
        self._compiled: list[tuple[str, re.Pattern[str]]] = []
        seen: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict) or "name" not in entry or "regex" not in entry:
                raise ValueError(f"pattern: each entry needs 'name' and 'regex', got {entry!r}")
            name = str(entry["name"])
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
                raise ValueError(
                    f"pattern: name {name!r} must be lowercase letters/digits/_/- "
                    "(it becomes the alerting category)"
                )
            if name in seen:
                raise ValueError(f"pattern: duplicate name {name!r}")
            seen.add(name)
            try:
                compiled = re.compile(str(entry["regex"]))
            except re.error as exc:
                raise ValueError(f"pattern: regex for {name!r} does not compile: {exc}") from exc
            self._compiled.append((name, compiled))

    async def check(self, stage, text: str) -> list[Finding]:
        findings: list[Finding] = []
        for name, pattern in self._compiled:
            for match in pattern.finditer(text):
                findings.append(
                    Finding(
                        guardrail=self.name,
                        stage=stage,
                        category=f"custom.{name}",
                        start=match.start(),
                        end=match.end(),
                        message=f"pattern '{name}' matched at offset {match.start()}",
                    )
                )
        return findings


#: The generous default ceiling for a bare ``- length`` declaration: ~4k tokens of
#: text, which no ordinary turn reaches and no runaway does either. Override per side.
DEFAULT_MAX_CHARS = 16_000


class Length(Guardrail):
    """Character ceilings on one side of a turn — the runaway guard.

    Options: ``{"max_input_chars": int, "max_output_chars": int}`` (default
    :data:`DEFAULT_MAX_CHARS` each, overridable per side). Findings carry no span —
    there is nothing to rewrite out of an over-long turn — so a ``redact`` action on
    this guardrail escalates to a block; use ``block`` (the default) or ``log``.
    """

    name: ClassVar[str] = "length"
    redactable: ClassVar[bool] = False

    def __init__(self, *, options: dict) -> None:
        super().__init__(options=options)
        for key in ("max_input_chars", "max_output_chars"):
            value = self.options.get(key, DEFAULT_MAX_CHARS)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"length: {key} must be a positive integer, got {value!r}")
            self.options.setdefault(key, value)

    async def check(self, stage, text: str) -> list[Finding]:
        limit = self.options["max_input_chars" if stage == "input" else "max_output_chars"]
        if len(text) <= limit:
            return []
        return [
            Finding(
                guardrail=self.name,
                stage=stage,
                category=f"length.{stage}",
                message=f"{stage} is {len(text)} characters, limit is {limit}",
            )
        ]


for _cls in (PiiPatterns, InjectionHeuristics, Pattern, Length):
    GUARDRAILS.register(_cls.name, _cls)
del _cls
