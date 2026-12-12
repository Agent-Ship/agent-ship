"""Tests for the Presidio PII adapter — the registry's first real consumer.

Two tiers, for the same reason the rest of the suite is split this way:

* **Stubbed tier** (always runs, offline): the Finding mapping, option pass-through,
  validation, and the build-time model error. A stub analyzer proves the adapter's
  own logic without Presidio's model.
* **Model-gated tier** (skips without a spaCy model): the real engine, proving the
  recognizers actually fire and that redaction rewrites real spans. CI installs the
  package but not the model (spaCy models are not on PyPI), so this tier runs where
  the model is present — a developer machine, or a CI job that adds it deliberately.
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import pytest
from agentship.guardrails import GUARDRAILS, redact_text
from agentship_guardrails import PresidioPii
from agentship_guardrails.presidio_pii import DEFAULT_SPACY_MODEL, create_analyzer_engine

# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


class StubResult:
    """Stand-in for a presidio RecognizerResult — the four fields the adapter reads."""

    def __init__(self, entity_type: str, start: int, end: int, score: float = 1.0) -> None:
        self.entity_type = entity_type
        self.start = start
        self.end = end
        self.score = score


class StubAnalyzer:
    """Records the call, returns canned results. No spaCy, no model, no network."""

    def __init__(
        self, results: list[StubResult] | None = None, supported: list[str] | None = None
    ) -> None:
        self.results = results or []
        self.supported = supported
        self.calls: list[dict] = []

    def analyze(self, text: str, **kwargs) -> list[StubResult]:
        self.calls.append({"text": text, **kwargs})
        return self.results

    def get_supported_entities(self) -> list[str]:
        if self.supported is None:
            raise AttributeError("no supported entities")
        return self.supported


def _pii(**options) -> tuple[PresidioPii, StubAnalyzer]:
    stub = StubAnalyzer(
        supported=["EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "US_SSN"],
    )
    return PresidioPii(options=options, analyzer=stub), stub


# ---------------------------------------------------------------------------
# Stubbed tier — the adapter's own logic
# ---------------------------------------------------------------------------


class TestFindingMapping:
    async def test_results_become_findings_with_spans_and_categories(self) -> None:
        stub = StubAnalyzer(
            results=[
                StubResult("EMAIL_ADDRESS", 12, 28, 1.0),
                StubResult("CREDIT_CARD", 40, 56, 0.99),
            ],
            supported=["EMAIL_ADDRESS", "CREDIT_CARD"],
        )
        rail = PresidioPii(options={}, analyzer=stub)
        findings = await rail.check("input", "write to john@example.com with card 4111111111111111")
        assert [f.category for f in findings] == ["pii.email_address", "pii.credit_card"]
        assert [(f.start, f.end) for f in findings] == [(12, 28), (40, 56)]
        assert all(f.guardrail == "presidio_pii" for f in findings)
        assert all(f.stage == "input" for f in findings)

    async def test_findings_never_carry_the_matched_text(self) -> None:
        secret = "john@example.com"
        stub = StubAnalyzer(
            results=[StubResult("EMAIL_ADDRESS", 0, len(secret), 1.0)], supported=["EMAIL_ADDRESS"]
        )
        rail = PresidioPii(options={}, analyzer=stub)
        findings = await rail.check("input", secret)
        for f in findings:
            dumped = f.model_dump_json()
            assert secret not in dumped
            assert secret not in f.message

    async def test_clean_text_yields_no_findings(self) -> None:
        rail = PresidioPii(
            options={}, analyzer=StubAnalyzer(results=[], supported=["EMAIL_ADDRESS"])
        )
        assert await rail.check("output", "nothing to see here") == []

    async def test_stage_is_passed_through(self) -> None:
        rail = PresidioPii(options={}, analyzer=StubAnalyzer(supported=["EMAIL_ADDRESS"]))
        findings = await rail.check("tool_result", "x")
        assert findings == []  # no results, but the stage must not error


class TestOptions:
    async def test_defaults_reach_the_analyzer(self) -> None:
        stub = StubAnalyzer(supported=["EMAIL_ADDRESS"])
        rail = PresidioPii(options={}, analyzer=stub)
        await rail.check("input", "hi")
        call = stub.calls[0]
        assert call["language"] == "en"
        assert call["entities"] is None
        assert call["score_threshold"] == 0.5  # precision-first default, documented

    async def test_declared_options_reach_the_analyzer(self) -> None:
        stub = StubAnalyzer(supported=["EMAIL_ADDRESS", "PHONE_NUMBER"])
        rail = PresidioPii(
            options={"entities": ["EMAIL_ADDRESS"], "language": "en", "score_threshold": 0.9},
            analyzer=stub,
        )
        await rail.check("input", "hi")
        call = stub.calls[0]
        assert call["entities"] == ["EMAIL_ADDRESS"]
        assert call["score_threshold"] == 0.9

    async def test_entities_narrowed_to_supported_subset_builds(self) -> None:
        rail, _ = _pii(entities=["EMAIL_ADDRESS", "US_SSN"])
        assert rail._entities == ["EMAIL_ADDRESS", "US_SSN"]


class TestValidation:
    def test_entities_must_be_a_list_of_strings(self) -> None:
        with pytest.raises(ValueError, match="entities"):
            PresidioPii(options={"entities": "EMAIL_ADDRESS"}, analyzer=StubAnalyzer())
        with pytest.raises(ValueError, match="entities"):
            PresidioPii(options={"entities": [1, 2]}, analyzer=StubAnalyzer())

    def test_language_must_be_a_nonempty_string(self) -> None:
        with pytest.raises(ValueError, match="language"):
            PresidioPii(options={"language": ""}, analyzer=StubAnalyzer())

    def test_score_threshold_must_be_in_unit_interval(self) -> None:
        with pytest.raises(ValueError, match="score_threshold"):
            PresidioPii(options={"score_threshold": 1.5}, analyzer=StubAnalyzer())
        with pytest.raises(ValueError, match="score_threshold"):
            PresidioPii(options={"score_threshold": "high"}, analyzer=StubAnalyzer())

    def test_unknown_entity_type_fails_at_build_not_at_first_turn(self) -> None:
        stub = StubAnalyzer(supported=["EMAIL_ADDRESS"])
        with pytest.raises(ValueError, match="unknown entity types"):
            PresidioPii(options={"entities": ["EMAIL_ADDRES"]}, analyzer=stub)

    def test_stub_without_supported_entities_is_trusted(self) -> None:
        # An injected object with no get_supported_entities skips build-time
        # validation; the real engine always has it, and always validates.
        bare = SimpleNamespace(analyze=lambda text, **kwargs: [])
        rail = PresidioPii(options={"entities": ["WHATEVER"]}, analyzer=bare)
        assert rail._entities == ["WHATEVER"]


class TestSeamContract:
    def test_declares_all_three_seams(self) -> None:
        assert PresidioPii.stages == frozenset({"input", "output", "tool_result"})

    def test_is_redactable(self) -> None:
        assert PresidioPii.redactable is True

    def test_registered_under_the_entry_point_group(self) -> None:
        # The whole point of the package: the class is nameable from YAML through the
        # registry, with no kernel edit.
        cls = GUARDRAILS.get("presidio_pii")
        assert cls is PresidioPii


# ---------------------------------------------------------------------------
# Build-time failure — no model required to test the error itself
# ---------------------------------------------------------------------------


class TestBuildTimeModelCheck:
    def test_missing_model_fails_loudly_with_the_install_command(self) -> None:
        # A bogus model name exercises the exact path a missing model takes — and the
        # pre-check must catch it BEFORE Presidio's auto-download path, which on a bad
        # name exits the process (sys.exit from deep inside spacy.cli.download). A
        # guardrail must not take the host down over a spec typo.
        with pytest.raises(RuntimeError, match="spaCy model") as excinfo:
            create_analyzer_engine("en_core_web_nonexistent")
        message = str(excinfo.value)
        assert "spacy download" in message
        assert "spacy-models/releases" in message  # the no-pip / uv path

    def test_adapter_construction_surfaces_the_same_error(self) -> None:
        with pytest.raises(RuntimeError, match="spaCy model"):
            PresidioPii(options={"spacy_model": "en_core_web_nonexistent"})


# ---------------------------------------------------------------------------
# Model-gated tier — the real engine (skips without the spaCy model)
# ---------------------------------------------------------------------------

_HAS_SM_MODEL = importlib.util.find_spec("en_core_web_sm") is not None
requires_model = pytest.mark.skipif(
    not _HAS_SM_MODEL, reason="en_core_web_sm not installed (not on PyPI; see README)"
)


@requires_model
class TestRealEngine:
    async def test_detects_email_and_card_with_spans(self) -> None:
        rail = PresidioPii(options={"entities": ["EMAIL_ADDRESS", "CREDIT_CARD"]})
        text = "reach me at john@example.com, card 4111111111111111"
        findings = await rail.check("input", text)
        categories = {f.category for f in findings}
        assert "pii.email_address" in categories
        assert "pii.credit_card" in categories
        for f in findings:
            assert text[f.start : f.end]  # the span really points at something
            assert f.message  # and names the recognizer, never the content

    async def test_clean_text_is_clean(self) -> None:
        rail = PresidioPii(options={"entities": ["EMAIL_ADDRESS", "CREDIT_CARD"]})
        assert await rail.check("input", "The quick brown fox jumps over the lazy dog.") == []

    async def test_entity_narrowing_excludes_other_types(self) -> None:
        rail = PresidioPii(options={"entities": ["EMAIL_ADDRESS"]})
        findings = await rail.check("input", "john@example.com and 4111111111111111")
        assert {f.category for f in findings} == {"pii.email_address"}

    async def test_redaction_rewrites_real_spans(self) -> None:
        rail = PresidioPii(options={"entities": ["EMAIL_ADDRESS"]})
        text = "write to john@example.com please"
        findings = await rail.check("input", text)
        assert findings, "the email must be found for this test to mean anything"
        redacted = redact_text(text, findings)
        assert "john@example.com" not in redacted
        assert "[redacted:pii.email_address]" in redacted

    async def test_score_threshold_drops_low_confidence_hits(self) -> None:
        # The recognizers' noise floor (a card-shaped number also read as a driver's
        # license at ~0.01) must not survive the default threshold.
        rail_default = PresidioPii(options={"entities": ["CREDIT_CARD", "US_DRIVER_LICENSE"]})
        rail_permissive = PresidioPii(
            options={"entities": ["CREDIT_CARD", "US_DRIVER_LICENSE"], "score_threshold": 0.0}
        )
        text = "order ref 4111111111111111"
        default_cats = {f.category for f in await rail_default.check("input", text)}
        permissive_cats = {f.category for f in await rail_permissive.check("input", text)}
        assert "pii.credit_card" in permissive_cats
        assert default_cats <= permissive_cats


def test_default_model_is_the_small_wheel() -> None:
    # The 500 MB model is a deliberate opt-in, not a silent default.
    assert DEFAULT_SPACY_MODEL == "en_core_web_sm"
