"""Sandboxes: where an agent's generated code runs, isolated from the host that runs the agent.

An agent that writes and executes code — a data analyst running pandas, a coder member running
tests — must never execute that code in the process that holds its credentials, its tenants'
conversations, or its siblings' state. A ``sandbox:`` block on an agent's spec gives it a
:class:`Sandbox`; code the agent runs executes *there*, never in the agent process.

Public surface: :class:`Sandbox` (the seam), :class:`ExecResult`, the :data:`SANDBOXES` registry
(entry-point group ``agentship.sandboxes``) and :func:`build_sandbox` (spec → sandbox, gated on the
isolation the spec demands).

The ``subprocess`` backend runs a local child process and isolates nothing; it exists for offline
tests and development and must be asked for with ``isolation: process``. See ADR 0009.
"""

from __future__ import annotations

from .base import (
    ISOLATION_LEVELS,
    SANDBOXES,
    ExecResult,
    Sandbox,
    build_sandbox,
    isolation_rank,
)

__all__ = [
    "ISOLATION_LEVELS",
    "SANDBOXES",
    "ExecResult",
    "Sandbox",
    "build_sandbox",
    "isolation_rank",
]
