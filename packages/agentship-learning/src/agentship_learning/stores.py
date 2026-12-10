"""Where revisions and the ledger live; backends plug in via ``agentship.learning_stores``."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import yaml
from agentship.errors import AgentShipError
from agentship.registry import Registry
from agentship.spec import AgentSpec
from pydantic import BaseModel, ConfigDict, Field

from .candidates import revision_id, spec_document

EventKind = Literal["proposed", "evaluated", "approved", "promoted", "rolled_back"]


class LedgerEvent(BaseModel):
    """One append-only ledger entry for an agent."""

    model_config = ConfigDict(extra="forbid")

    event: EventKind
    revision: str
    at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    by: str | None = None
    parent: str | None = None
    note: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class LearningStore(Protocol):
    """Persistence only; the promotion rules live in :class:`~agentship_learning.Evolution`."""

    def append(self, agent: str, event: LedgerEvent) -> None: ...

    def events(self, agent: str) -> list[LedgerEvent]: ...

    def save_revision(self, spec: AgentSpec) -> str: ...

    def load_revision(self, agent: str, revision: str) -> AgentSpec: ...


class FileStore:
    """``<root>/<agent>/revisions/<rev>.yaml`` plus ``<root>/<agent>/ledger.jsonl``.

    Plain files so the store can sit in the agent's repo and a promotion is a reviewable diff.
    """

    def __init__(self, location: str | Path) -> None:
        self.root = Path(str(location).removeprefix("file://"))

    def _ledger(self, agent: str) -> Path:
        return self.root / agent / "ledger.jsonl"

    def _revision(self, agent: str, revision: str) -> Path:
        return self.root / agent / "revisions" / f"{revision}.yaml"

    def append(self, agent: str, event: LedgerEvent) -> None:
        path = self._ledger(agent)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as fh:
            fh.write(event.model_dump_json(exclude_none=True) + "\n")

    def events(self, agent: str) -> list[LedgerEvent]:
        path = self._ledger(agent)
        if not path.exists():
            return []
        lines = path.read_text().splitlines()
        return [LedgerEvent.model_validate_json(line) for line in lines if line.strip()]

    def save_revision(self, spec: AgentSpec) -> str:
        revision = revision_id(spec)
        path = self._revision(spec.name, revision)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(spec_document(spec), sort_keys=False))
        return revision

    def load_revision(self, agent: str, revision: str) -> AgentSpec:
        path = self._revision(agent, revision)
        if not path.exists():
            raise AgentShipError(f"agent {agent!r} has no revision {revision!r}")
        return AgentSpec(**yaml.safe_load(path.read_text()))


STORES: Registry[type[LearningStore]] = Registry(
    "agentship.learning_stores", label="learning store"
)


def open_store(location: str) -> LearningStore:
    """Open ``location``: ``<scheme>://...`` picks the store named ``scheme``; a path is files."""
    scheme, sep, _ = location.partition("://")
    name = scheme if sep else "file"
    factory = STORES.get(name)
    if factory is None:
        raise AgentShipError(f"no learning store {name!r} is installed (have: {STORES.names()})")
    return factory(location)
