"""Turn recorded turns plus human feedback into a frozen, content-addressed dataset.

A :class:`Dataset` is the population a candidate is judged on. Its ``version`` is a digest of its
examples, so a gate decision names exactly the data it was made on and a changed dataset can never
be mistaken for the old one (Kitaru calls the same idea an immutable cohort version).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from ..errors import AgentShipError
from ..observability import semconv
from .traces import RecordedTrace


class Feedback(BaseModel):
    """A human (or upstream annotation) judgement on one recorded turn, keyed by trace id.

    ``rating: up`` with no ``expected`` keeps the recorded answer as the reference, so an approved
    answer becomes a regression check. ``expected`` is a correction: what the agent should have
    said, which the turn is scored against from then on.
    """

    model_config = ConfigDict(extra="forbid")

    trace_id: str
    rating: Literal["up", "down"] | None = None
    expected: str | None = None
    note: str | None = None


class Example(BaseModel):
    """One dataset row: the input a real user sent and what a correct answer must contain."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    input: str
    expected: str | None = None
    recorded_output: str | None = None
    rating: Literal["up", "down"] | None = None
    thread_id: str | None = None
    model: str | None = None
    cost_usd: float | None = None


def load_feedback(path: str | Path) -> dict[str, Feedback]:
    """Load feedback JSON lines into a ``trace_id → Feedback`` map (a later line wins)."""
    out: dict[str, Feedback] = {}
    for lineno, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            fb = Feedback.model_validate_json(line)
        except ValidationError as exc:
            raise AgentShipError(f"{path}:{lineno}: invalid feedback: {exc}") from exc
        out[fb.trace_id] = fb
    return out


def examples_from_traces(
    traces: Iterable[RecordedTrace],
    feedback: Mapping[str, Feedback] | None = None,
    *,
    agent: str | None = None,
) -> list[Example]:
    """Build one :class:`Example` per successful recorded turn that carries its input.

    Turns recorded without ``capture_content`` have no input text and are skipped: there is
    nothing to replay. Errored turns are skipped unless feedback supplies an ``expected`` answer,
    because a correction is exactly what turns a failure into a useful example.
    """
    feedback = feedback or {}
    out: list[Example] = []
    for trace in traces:
        attrs = trace.root_attrs
        if agent is not None and attrs.get(semconv.AS_AGENT_NAME) != agent:
            continue
        text = attrs.get(semconv.OI_INPUT_VALUE)
        if not isinstance(text, str) or not text:
            continue
        fb = feedback.get(trace.trace_id)
        if trace.view.root.status == "error" and not (fb and fb.expected):
            continue
        recorded = attrs.get(semconv.OI_OUTPUT_VALUE)
        expected = fb.expected if fb and fb.expected else None
        if expected is None and fb is not None and fb.rating == "up" and isinstance(recorded, str):
            expected = recorded
        models = [m.attrs.get(semconv.GEN_AI_REQUEST_MODEL) for m in trace.view.model_spans()]
        costs = [m.attrs.get(semconv.AS_COST_USD) for m in trace.view.model_spans()]
        out.append(
            Example(
                id=trace.trace_id,
                input=text,
                expected=expected,
                recorded_output=recorded if isinstance(recorded, str) else None,
                rating=fb.rating if fb else None,
                thread_id=attrs.get(semconv.THREAD_ID),
                model=next((m for m in models if m), None),
                cost_usd=sum(c for c in costs if isinstance(c, int | float)) or None,
            )
        )
    return out


class Dataset(BaseModel):
    """A named, frozen set of examples; ``version`` is the digest of their content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    examples: tuple[Example, ...]

    @property
    def version(self) -> str:
        """The first 12 hex chars of a SHA-256 over the canonical examples."""
        body = json.dumps(
            [e.model_dump(mode="json") for e in self.examples],
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(body.encode()).hexdigest()[:12]

    @property
    def scored(self) -> tuple[Example, ...]:
        """The examples a gate can score: those with an expected answer."""
        return tuple(e for e in self.examples if e.expected is not None)

    def save(self, path: str | Path) -> None:
        """Write as JSON lines: a header line with the name, then one example per line."""
        lines = [json.dumps({"dataset": self.name})]
        lines += [e.model_dump_json(exclude_none=True) for e in self.examples]
        Path(path).write_text("\n".join(lines) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> Dataset:
        """Read a file written by :meth:`save`."""
        lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
        if not lines or "dataset" not in json.loads(lines[0]):
            raise AgentShipError(f"{path}: not an AgentShip dataset (missing header line)")
        try:
            examples = tuple(Example.model_validate_json(ln) for ln in lines[1:])
        except ValidationError as exc:
            raise AgentShipError(f"{path}: invalid example: {exc}") from exc
        return cls(name=json.loads(lines[0])["dataset"], examples=examples)
