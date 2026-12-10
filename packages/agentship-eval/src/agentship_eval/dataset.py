"""Evaluation dataset models and JSONL/YAML loaders."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from agentship.errors import AgentShipError
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class EvalCase(BaseModel):
    """One evaluation example: input text plus optional scoring expectations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    input: str
    expected: str | None = None
    expected_json: dict[str, Any] | None = None
    pattern: str | None = None
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalDataset(BaseModel):
    """Immutable, content-addressed collection of :class:`EvalCase` items."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    cases: tuple[EvalCase, ...]
    version: str

    @classmethod
    def from_cases(cls, cases: Sequence[EvalCase], *, name: str = "dataset") -> EvalDataset:
        """Build a dataset with a deterministic 16-hex SHA-256 content version."""
        frozen = tuple(cases)
        canonical = json.dumps(
            [c.model_dump(mode="json") for c in frozen],
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        return cls(name=name, cases=frozen, version=digest)


def _parse_case(raw: Any, index: int, source: Path) -> EvalCase:
    if not isinstance(raw, dict):
        raise AgentShipError(f"{source}: case #{index} must be a mapping")
    data = dict(raw)
    data.setdefault("id", f"case-{index:03d}")
    try:
        return EvalCase.model_validate(data)
    except ValidationError as exc:
        raise AgentShipError(f"{source}: invalid case #{index}: {exc}") from exc


def load_dataset(path: str | Path) -> EvalDataset:
    """Load an evaluation dataset from a ``.jsonl``, ``.yaml``, or ``.yml`` file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise AgentShipError(f"dataset not found: {file_path}")

    suffix = file_path.suffix.lower()
    text = file_path.read_text(encoding="utf-8")
    name = file_path.stem

    if suffix == ".jsonl":
        raw_items: list[Any] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw_items.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise AgentShipError(f"{file_path}:{lineno}: invalid JSON: {exc}") from exc
    elif suffix in {".yaml", ".yml"}:
        try:
            loaded = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise AgentShipError(f"{file_path}: invalid YAML: {exc}") from exc
        if isinstance(loaded, dict) and isinstance(loaded.get("cases"), list):
            name = str(loaded.get("name") or name)
            raw_items = loaded["cases"]
        elif isinstance(loaded, list):
            raw_items = loaded
        else:
            raise AgentShipError(
                f"{file_path}: YAML dataset must be a list or mapping with a 'cases' list"
            )
    else:
        raise AgentShipError(
            f"{file_path}: unsupported dataset format {suffix!r} (expected .jsonl or .yaml)"
        )

    if not raw_items:
        raise AgentShipError(f"{file_path}: dataset contains no cases")

    cases = [_parse_case(item, idx, file_path) for idx, item in enumerate(raw_items, start=1)]
    return EvalDataset.from_cases(cases, name=name)
