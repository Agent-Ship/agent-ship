"""The evolution store: versioned revisions plus an append-only ledger of every decision.

Layout under the store root, one directory per agent::

    <root>/<agent>/revisions/<revision>.yaml   # the full spec, content-addressed
    <root>/<agent>/ledger.jsonl                # proposed / evaluated / approved / promoted events

Plain files on purpose: the store can live in the agent's git repo (reviewable as a diff) or on a
volume, and the database-backed store a multi-replica control plane needs can implement the same
methods later. The ledger is the source of truth; the active revision is the last ``promoted`` or
``rolled_back`` event.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ..errors import AgentShipError
from ..spec import AgentSpec
from .candidates import revision_id, spec_document
from .gate import GateDecision

EventKind = Literal["proposed", "evaluated", "approved", "promoted", "rolled_back"]


class LedgerEvent(BaseModel):
    """One line of the ledger."""

    model_config = ConfigDict(extra="forbid")

    event: EventKind
    revision: str
    at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    by: str | None = None
    parent: str | None = None
    note: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class EvolutionStore:
    """Revisions and ledger for every agent under ``root``."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _dir(self, agent: str) -> Path:
        return self.root / agent

    def _ledger(self, agent: str) -> Path:
        return self._dir(agent) / "ledger.jsonl"

    def _append(self, agent: str, event: LedgerEvent) -> LedgerEvent:
        path = self._ledger(agent)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as fh:
            fh.write(event.model_dump_json(exclude_none=True) + "\n")
        return event

    def history(self, agent: str) -> list[LedgerEvent]:
        """Every ledger event for ``agent``, oldest first."""
        path = self._ledger(agent)
        if not path.exists():
            return []
        return [
            LedgerEvent.model_validate_json(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]

    def active(self, agent: str) -> str | None:
        """The revision currently promoted for ``agent``, or ``None`` before the first one."""
        for event in reversed(self.history(agent)):
            if event.event in ("promoted", "rolled_back"):
                return event.revision
        return None

    def spec(self, agent: str, revision: str) -> AgentSpec:
        """Load the stored spec for ``revision``."""
        path = self._dir(agent) / "revisions" / f"{revision}.yaml"
        if not path.exists():
            raise AgentShipError(f"agent {agent!r} has no revision {revision!r}")
        return AgentSpec(**yaml.safe_load(path.read_text()))

    def _save(self, spec: AgentSpec) -> str:
        revision = revision_id(spec)
        path = self._dir(spec.name) / "revisions" / f"{revision}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(yaml.safe_dump(spec_document(spec), sort_keys=False))
        return revision

    def bootstrap(self, spec: AgentSpec, *, by: str) -> str:
        """Record ``spec`` as the agent's first active revision (what is deployed today).

        A no-op returning the active revision when the agent already has one.
        """
        current = self.active(spec.name)
        if current is not None:
            return current
        revision = self._save(spec)
        self._append(spec.name, LedgerEvent(event="proposed", revision=revision, by=by))
        self._append(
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
        """Store a candidate derived from ``parent`` and record why it was proposed."""
        self.spec(spec.name, parent)
        revision = self._save(spec)
        self._append(
            spec.name,
            LedgerEvent(
                event="proposed",
                revision=revision,
                parent=parent,
                by=by,
                note=rationale,
                data={"overlay": dict(overlay)} if overlay else {},
            ),
        )
        return revision

    def record_evaluation(
        self, agent: str, revision: str, *, baseline: str, decision: GateDecision, by: str
    ) -> LedgerEvent:
        """Record a gate decision for ``revision`` measured against ``baseline``."""
        self.spec(agent, revision)
        return self._append(
            agent,
            LedgerEvent(
                event="evaluated",
                revision=revision,
                parent=baseline,
                by=by,
                data=decision.to_dict(),
            ),
        )

    def _passing_evaluation(self, agent: str, revision: str) -> int:
        """Index of the latest passing evaluation of ``revision`` against the active revision."""
        active = self.active(agent)
        history = self.history(agent)
        for index in range(len(history) - 1, -1, -1):
            event = history[index]
            if event.event == "evaluated" and event.revision == revision:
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

    def approve(
        self, agent: str, revision: str, *, by: str, note: str | None = None
    ) -> LedgerEvent:
        """Record a named human's approval; refused unless the latest gate run passed."""
        if not by.strip():
            raise AgentShipError("an approval must name the person approving")
        self._passing_evaluation(agent, revision)
        return self._append(
            agent, LedgerEvent(event="approved", revision=revision, by=by, note=note)
        )

    def promote(
        self, agent: str, revision: str, *, by: str, write_to: str | Path | None = None
    ) -> LedgerEvent:
        """Make ``revision`` active: needs a passing gate run, then an approval after it.

        ``write_to`` (a spec YAML path) is overwritten with the promoted spec, which is how a
        GitOps deploy (Argo CD / Flux watching the repo) picks the change up.
        """
        evaluated_at = self._passing_evaluation(agent, revision)
        history = self.history(agent)
        approvals = [
            e
            for e in history[evaluated_at + 1 :]
            if e.event == "approved" and e.revision == revision
        ]
        if not approvals:
            raise AgentShipError(
                f"revision {revision} passed its gate but has no human approval since; run "
                "`agentship learn approve` first"
            )
        previous = self.active(agent)
        event = self._append(
            agent,
            LedgerEvent(
                event="promoted",
                revision=revision,
                parent=previous,
                by=by,
                data={"approved_by": approvals[-1].by},
            ),
        )
        if write_to is not None:
            self._write(agent, revision, write_to)
        return event

    def rollback(self, agent: str, *, by: str, write_to: str | Path | None = None) -> LedgerEvent:
        """Re-activate the revision that was active before the current one."""
        promoted = [e for e in self.history(agent) if e.event in ("promoted", "rolled_back")]
        if not promoted or promoted[-1].parent is None:
            raise AgentShipError(f"agent {agent!r} has no earlier revision to roll back to")
        target = promoted[-1].parent
        event = self._append(
            agent,
            LedgerEvent(
                event="rolled_back",
                revision=target,
                parent=promoted[-1].revision,
                by=by,
            ),
        )
        if write_to is not None:
            self._write(agent, target, write_to)
        return event

    def _write(self, agent: str, revision: str, path: str | Path) -> None:
        Path(path).write_text(
            yaml.safe_dump(spec_document(self.spec(agent, revision)), sort_keys=False)
        )


def ledger_json(events: list[LedgerEvent]) -> str:
    """Render ledger events as indented JSON (for the CLI's ``--json``)."""
    return json.dumps([e.model_dump(exclude_none=True) for e in events], indent=2)
