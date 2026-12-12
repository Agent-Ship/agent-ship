"""Presidio PII screening — NER-grade detection behind the ``agentship.guardrails`` registry.

This is the first real consumer of the guardrail registry (ADR 0012), and the point
is the same one the whole kernel is built on: **integrate, don't reinvent**. Presidio
is the best-of-breed PII analyzer — pattern recognizers plus spaCy NER, maintained by
its own community — and the house move is to put it behind the one port every other
guardrail implements, so a deployment gets it by *declaring* it::

    guardrails:
      checks:
        - guardrail: presidio_pii
          action: redact
          stages: [input, output, tool_result]

What the adapter adds on top of Presidio is small on purpose:

* **The Finding contract.** Presidio's results become :class:`agentship.guardrails.Finding`
  objects — category, span, never matched text — so they ride traces, redaction and the
  middleware's action semantics exactly like a built-in's would. The middleware cannot
  tell a built-in from an adapter, and neither should an operator's alerting.
* **Build-time failure.** The analyzer engine is created when the check is built, not
  when the first user's turn arrives. A missing spaCy model fails ``agentship build``
  with the exact install command, not a 500 at request time.
* **A precision-first default.** ``score_threshold`` defaults to ``0.5``: a rail that
  can *block* turns should not fire on a recognizer's noise floor, and the recognizers'
  confident hits (email, card, SSN patterns score ~1.0) all survive it. Operators who
  want recall over precision lower it deliberately, in the spec, where the choice is
  visible.

Categories are Presidio's entity types, lower-cased: ``pii.email_address``,
``pii.person``, ``pii.credit_card``. They are a distinct vocabulary from the built-in
``pii_patterns`` rail's curated categories (``pii.email``, ``pii.us_phone``); an alert
on the ``pii.*`` prefix catches either, and the entity type names the recognizer that
fired, which is what an operator tuning the rail needs to see.

Latency, honestly: spaCy NER costs a few milliseconds on a short message and grows
with length (chunked). ``check`` is therefore synchronous — it blocks the event loop
for the duration, like every built-in. A deployment screening long documents at high
concurrency should run the service with workers, or narrow ``entities`` to the pattern
recognizers (email, phone, card) that cost microseconds.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from agentship.guardrails import Finding, Guardrail

__all__ = ["PresidioPii", "create_analyzer_engine"]

#: The default spaCy model. ``en_core_web_sm`` is a ~12 MB wheel; Presidio's own
#: default (``en_core_web_lg``, ~500 MB) buys NER recall most PII screens do not
#: need on day one, and a default that silently downloads half a gigabyte is not a
#: default. Operators who want the larger model name it in the spec.
DEFAULT_SPACY_MODEL = "en_core_web_sm"

#: Install hint for a missing model, keyed by nothing — the model name is interpolated
#: into the message at the raise site. The direct wheel URL is listed because spaCy's
#: models are not on PyPI: environments without pip (uv-managed venvs, most CI) need
#: the URL form, and a bare ``python -m spacy download`` failure with no follow-up is
#: the exact dead end this message exists to prevent.
_MODEL_MISSING_HINT = (
    "the spaCy model {model!r} is not installed. Install it with one of:\n"
    "  python -m spacy download {model}\n"
    "  pip install https://github.com/explosion/spacy-models/releases/download/"
    "{model_underscored}-3.8.0/{model_underscored}-3.8.0-py3-none-any.whl\n"
    "(spaCy models are not on PyPI; the URL form works without pip)"
)


def create_analyzer_engine(spacy_model: str = DEFAULT_SPACY_MODEL, language: str = "en") -> Any:
    """Build a Presidio ``AnalyzerEngine`` over an explicit spaCy model.

    Fails at build time, loudly, when the model is missing — that is the whole point
    of creating the engine here instead of on first use. The engine is bound to the
    declared language/model pair; pairing a non-English language with an English model
    is the operator's call, made visibly in the spec.

    The model's presence is checked **before** Presidio sees it, on purpose: Presidio's
    loader auto-downloads a missing model (``spacy.cli.download``), which means a
    typo'd ``spacy_model`` in a spec would otherwise trigger a silent multi-hundred-
    megabyte download — and on a bad name, a ``sys.exit(1)`` from deep inside spaCy's
    CLI, killing whatever process happened to be building the agent. A guardrail must
    not take the host down over a spec typo; the model is a deployment decision, made
    here with the install command in the error.
    """
    import spacy.util
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    def _missing() -> RuntimeError:
        model_underscored = spacy_model.replace("-", "_")
        return RuntimeError(
            _MODEL_MISSING_HINT.format(model=spacy_model, model_underscored=model_underscored)
        )

    # Same presence test Presidio's own loader uses, run first so the auto-download
    # path — and its sys.exit — is never reached from a library call.
    if not (spacy.util.is_package(spacy_model) or Path(spacy_model).exists()):
        raise _missing()

    config = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": language, "model_name": spacy_model}],
    }
    try:
        nlp_engine = NlpEngineProvider(nlp_configuration=config).create_engine()
    except (OSError, SystemExit) as exc:  # E050 from spacy.load; SystemExit is spaCy's
        # download-failure path — caught deliberately: a spec typo must fail the build
        # with a message, never exit the process that is building the agent.
        raise _missing() from exc
    return AnalyzerEngine(nlp_engine=nlp_engine)


class PresidioPii(Guardrail):
    """Screen text for PII with Presidio; findings carry category + span, never content.

    Options (all optional):

    * ``entities`` — list of Presidio entity types to screen for
      (``[EMAIL_ADDRESS, PHONE_NUMBER, ...]``). Default: every recognizer the engine
      loads, NER included. Narrow it to the pattern recognizers for microseconds-per-
      message screening instead of milliseconds.
    * ``language`` — Presidio language code, default ``"en"``.
    * ``score_threshold`` — findings below this score are dropped. Default ``0.5``
      (precision-first; see module docstring). ``0.0`` trusts the recognizers wholly.
    * ``spacy_model`` — the spaCy model the engine runs on. Default
      ``"en_core_web_sm"``; ``"en_core_web_lg"`` for maximum NER recall. The model
      must already be installed: the adapter fails the build with the install command
      rather than auto-downloading half a gigabyte (or exiting the process) on a typo.

    The engine is created in ``__init__`` — i.e. at agent-build time, since the
    middleware instantiates every declared check then. A missing model therefore
    fails ``agentship build`` / service startup, with the install command in the
    error, rather than the first turn.

    ``analyzer`` is a constructor keyword, not a spec option: tests and embedders
    inject a stub or a preconfigured engine; YAML declares the four options above.
    """

    name = "presidio_pii"
    #: Presidio results always carry spans, so the ``redact`` action can always rewrite.
    redactable = True

    def __init__(self, *, options: dict, analyzer: Any = None) -> None:
        super().__init__(options=options)
        entities = self.options.get("entities")
        if entities is not None and (
            not isinstance(entities, list) or not all(isinstance(e, str) for e in entities)
        ):
            raise ValueError(
                "presidio_pii: 'entities' must be a list of Presidio entity type names, "
                "e.g. [EMAIL_ADDRESS]"
            )
        language = self.options.get("language", "en")
        if not isinstance(language, str) or not language:
            raise ValueError(
                "presidio_pii: 'language' must be a non-empty string (a Presidio language code)"
            )
        score_threshold = self.options.get("score_threshold", 0.5)
        if (
            not isinstance(score_threshold, (int, float))
            or not 0.0 <= float(score_threshold) <= 1.0
        ):
            raise ValueError("presidio_pii: 'score_threshold' must be a number in [0, 1]")
        spacy_model = self.options.get("spacy_model", DEFAULT_SPACY_MODEL)
        if not isinstance(spacy_model, str) or not spacy_model:
            raise ValueError("presidio_pii: 'spacy_model' must be a non-empty spaCy model name")

        self._language: str = language
        self._entities: list[str] | None = list(entities) if entities else None
        self._score_threshold: float = float(score_threshold)
        self._analyzer = (
            analyzer if analyzer is not None else create_analyzer_engine(spacy_model, language)
        )

        # A typo'd entity name should fail the build, not the first turn that happens
        # to contain it. Only the real engine knows the supported set; an injected
        # stub is trusted as-is.
        supported = getattr(self._analyzer, "get_supported_entities", None)
        if self._entities and callable(supported):
            known = set(supported())
            unknown = [e for e in self._entities if e not in known]
            if unknown:
                raise ValueError(
                    f"presidio_pii: unknown entity types {unknown}; supported: {sorted(known)}"
                )

    async def check(self, stage: str, text: str) -> list[Finding]:
        # ``analyze`` is synchronous, CPU-bound spaCy NER — milliseconds per message,
        # far more on a long tool result. Called inline it would stall the event loop,
        # and with it every other turn the service is serving; a worker thread keeps
        # the loop free.
        results = await asyncio.to_thread(
            self._analyzer.analyze,
            text,
            language=self._language,
            entities=self._entities,
            score_threshold=self._score_threshold,
        )
        return [
            Finding(
                guardrail=self.name,
                stage=stage,  # type: ignore[arg-type]
                category=f"pii.{result.entity_type.lower()}",
                start=result.start,
                end=result.end,
                # Never the matched text — the finding rides traces and error bodies.
                message=f"presidio recognized {result.entity_type} (score {result.score:.2f})",
            )
            for result in results
        ]
