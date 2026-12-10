"""Plugin registry for ``agentship.memory_stores`` and per-task store override."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from ..errors import CapabilityError
from ..registry import Registry

MEMORY_STORES: Registry[Any] = Registry("agentship.memory_stores", label="memory store")

#: Optional per-task store override (for tests or custom runtimes).
current_memory: ContextVar[Any | None] = ContextVar("agentship_current_memory", default=None)


def get_memory() -> Any | None:
    """Return the active per-task memory store override, or ``None``."""
    return current_memory.get()


def resolve_memory_store(name: str) -> Any:
    """Look up a long-term memory store plugin by registered name."""
    store_cls = MEMORY_STORES.get(name)
    if store_cls is None:
        known = ", ".join(MEMORY_STORES.names()) or "none (install agentship-memory)"
        raise CapabilityError(f"memory store {name!r} is not registered; available: {known}")
    return store_cls


__all__ = [
    "MEMORY_STORES",
    "current_memory",
    "get_memory",
    "resolve_memory_store",
]
