"""Frozen, content-addressed evaluation datasets (JSONL and YAML)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..errors import AgentShipError


class EvalCase(BaseModel):
    """One evaluation row: input text plus optional expectations for scorers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    input: str
    expected: str | None = None
    expected_json: dict[str, Any] | None = None
    pattern: str | None = None
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalDataset(BaseModel):
    """An immutable, content-addressed collection of :class:`EvalCase` items."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    cases: tuple[EvalCase, ...]
    version: str

    @classmethod
    def from_cases(cls, cases: Sequence[EvalCase], *, name: str = "dataset") -> EvalDataset:
        """Build a dataset and compute its deterministic 16-hex content digest."""
        frozen = tuple(cases)
        canonical = json.dumps(
            [c.model_dump(mode="json") for c in frozen], sort_keys=True, separators=(",", ":")
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        return cls(name=name, cases=frozen, version=digest)


def _parse_case(raw: Any, index: int, source: str) -> EvalCase:
    if not isinstance(raw, dict):
        raise AgentShipError(f"{source}: case #{index} must be a mapping")
    data = dict(raw)
    data.setdefault("id", f"case-{index:03d}")
    try:
        return EvalCase.model_validate(data)
    except ValidationError as exc:
        raise AgentShipError(f"{source}: invalid case #{index}: {exc}") from exc


def load_dataset(path: str | Path) -> EvalDataset:
    """Load an :class:`EvalDataset` from a ``.jsonl`` or ``.yaml``/``.yml`` file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise AgentShipError(f"dataset not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".jsonl":
        cases: list[EvalCase] = []
        for lineno, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AgentShipError(f"{file_path}:{lineno}: invalid JSON: {exc}") from exc
            cases.append(_parse_case(raw, len(cases) + 1, f"{file_path}:{lineno}"))
        if not cases:
            raise AgentShipError(f"{file_path}: dataset contains no cases")
        return EvalDataset.from_cases(cases, name=file_path.stem)

    if suffix in {".yaml", ".yml"}:
        try:
            doc = yaml.safe_load(file_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise AgentShipError(f"{file_path}: invalid YAML: {exc}") from exc
        if isinstance(doc, list):
            raw_cases, name = doc, file_path.stem
        elif isinstance(doc, dict) and isinstance(doc.get("cases"), list):
            raw_cases = doc["cases"]
            name = str(doc.get("name") or file_path.stem)
        else:
            raise AgentShipError(f"{file_path}: expected a list of cases or a mapping with 'cases'")
        if not raw_cases:
            raise AgentShipError(f"{file_path}: dataset contains no cases")
        cases = [_parse_case(row, i, str(file_path)) for i, row in enumerate(raw_cases, 1)]
        return EvalDataset.from_cases(cases, name=name)

    raise AgentShipError(
        f"{file_path}: unsupported dataset format {suffix!r} (use .jsonl or .yaml)"
    )
