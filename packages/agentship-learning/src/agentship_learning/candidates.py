"""Candidates are overlays limited to :data:`TUNABLE_FIELDS`, identified by content.

Engine, tools, durability and exposure stay fixed, so learning never widens permissions.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from agentship.errors import SpecError
from agentship.spec import AgentSpec
from pydantic import ValidationError

#: Spec fields a candidate may change. Everything else is the agent's identity and contract.
TUNABLE_FIELDS = frozenset({"prompt", "model", "params", "skills"})


def spec_document(spec: AgentSpec) -> dict[str, Any]:
    """The canonical, YAML-ready document for a spec (defaults omitted, JSON-typed)."""
    return spec.model_dump(mode="json", exclude_defaults=True)


def revision_id(spec: AgentSpec) -> str:
    """A stable 12-hex-char id: the SHA-256 of the canonical spec document."""
    body = json.dumps(spec_document(spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()[:12]


def apply_overlay(spec: AgentSpec, overlay: Mapping[str, Any]) -> AgentSpec:
    """Return ``spec`` with ``overlay`` applied (``params`` merges key by key).

    Raises :class:`SpecError` for a non-tunable field or an invalid result.
    """
    illegal = sorted(set(overlay) - TUNABLE_FIELDS)
    if illegal:
        raise SpecError(
            f"a candidate may only change {sorted(TUNABLE_FIELDS)}; it tried to change {illegal}"
        )
    doc = spec_document(spec)
    for key, value in overlay.items():
        if key == "params" and isinstance(value, Mapping):
            doc["params"] = {**(doc.get("params") or {}), **value}
        else:
            doc[key] = value
    try:
        return AgentSpec(**doc)
    except ValidationError as exc:
        raise SpecError(f"candidate is not a valid spec: {exc}") from exc
