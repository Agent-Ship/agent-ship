"""The promotion rules: a candidate needs a passing gate run, then a named human approval."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from agentship.errors import AgentShipError
from agentship.spec import AgentSpec

from .candidates import spec_document
from .gate import GateDecision
from .stores import LearningStore, LedgerEvent

_ACTIVATIONS = ("promoted", "rolled_back")


class Evolution:
    """One agent fleet's revision history over a :class:`LearningStore`."""

    def __init__(self, store: LearningStore) -> None:
        self.store = store

    def history(self, agent: str) -> list[LedgerEvent]:
        return self.store.events(agent)

    def active(self, agent: str) -> str | None:
        """The revision serving now: the latest promoted or rolled-back one."""
        for event in reversed(self.history(agent)):
            if event.event in _ACTIVATIONS:
                return event.revision
        return None

    def spec(self, agent: str, revision: str) -> AgentSpec:
        return self.store.load_revision(agent, revision)

    def bootstrap(self, spec: AgentSpec, *, by: str) -> str:
        """Record ``spec`` as the first active revision; returns the active one if there is one."""
        current = self.active(spec.name)
        if current is not None:
            return current
        revision = self.store.save_revision(spec)
        self.store.append(spec.name, LedgerEvent(event="proposed", revision=revision, by=by))
        self.store.append(
            spec.name, LedgerEvent(event="promoted", revision=revision, by=by, note="bootstrap")
        )
        return revision

    def propose(
        self,
        spec: AgentSpec,
        *,
        parent: str,
        by: str,
        rationale: str | None = None,
        overlay: Mapping[str, Any] | None = None,
    ) -> str:
        self.spec(spec.name, parent)
        revision = self.store.save_revision(spec)
        event = LedgerEvent(
            event="proposed",
            revision=revision,
            parent=parent,
            by=by,
            note=rationale,
            data={"overlay": dict(overlay)} if overlay else {},
        )
        self.store.append(spec.name, event)
        return revision

    def record_evaluation(
        self, agent: str, revision: str, *, baseline: str, decision: GateDecision, by: str
    ) -> LedgerEvent:
        self.spec(agent, revision)
        event = LedgerEvent(
            event="evaluated", revision=revision, parent=baseline, by=by, data=decision.to_dict()
        )
        self.store.append(agent, event)
        return event

    def approve(
        self, agent: str, revision: str, *, by: str, note: str | None = None
    ) -> LedgerEvent:
        if not by.strip():
            raise AgentShipError("an approval must name the person approving")
        self._passing_evaluation(agent, revision)
        event = LedgerEvent(event="approved", revision=revision, by=by, note=note)
        self.store.append(agent, event)
        return event

    def promote(
        self, agent: str, revision: str, *, by: str, write_to: str | Path | None = None
    ) -> LedgerEvent:
        """Activate ``revision``; ``write_to`` gets the promoted spec YAML for a GitOps deploy."""
        evaluated_at = self._passing_evaluation(agent, revision)
        approvals = [
            e
            for e in self.history(agent)[evaluated_at + 1 :]
            if e.event == "approved" and e.revision == revision
        ]
        if not approvals:
            raise AgentShipError(
                f"revision {revision} passed its gate but has no human approval since; run "
                "`agentship learn approve` first"
            )
        event = LedgerEvent(
            event="promoted",
            revision=revision,
            parent=self.active(agent),
            by=by,
            data={"approved_by": approvals[-1].by},
        )
        self.store.append(agent, event)
        if write_to is not None:
            self._write(agent, revision, write_to)
        return event

    def rollback(self, agent: str, *, by: str, write_to: str | Path | None = None) -> LedgerEvent:
        """Re-activate the revision that was active before the current one."""
        activations = [e for e in self.history(agent) if e.event in _ACTIVATIONS]
        if not activations or activations[-1].parent is None:
            raise AgentShipError(f"agent {agent!r} has no earlier revision to roll back to")
        current = activations[-1]
        event = LedgerEvent(
            event="rolled_back", revision=current.parent, parent=current.revision, by=by
        )
        self.store.append(agent, event)
        if write_to is not None:
            self._write(agent, event.revision, write_to)
        return event

    def _passing_evaluation(self, agent: str, revision: str) -> int:
        """Index of the latest gate run of ``revision``, which must pass against the active one."""
        active = self.active(agent)
        history = self.history(agent)
        for index in range(len(history) - 1, -1, -1):
            event = history[index]
            if event.event != "evaluated" or event.revision != revision:
                continue
            if event.parent != active:
                raise AgentShipError(
                    f"revision {revision} was evaluated against {event.parent}, but the "
                    f"active revision is now {active}; evaluate it again"
                )
            if not event.data.get("passed"):
                raise AgentShipError(
                    f"revision {revision} failed its gate: "
                    + "; ".join(event.data.get("reasons", []))
                )
            return index
        raise AgentShipError(f"revision {revision} has not been evaluated against {active}")

    def _write(self, agent: str, revision: str, path: str | Path) -> None:
        document = spec_document(self.spec(agent, revision))
        Path(path).write_text(yaml.safe_dump(document, sort_keys=False))
