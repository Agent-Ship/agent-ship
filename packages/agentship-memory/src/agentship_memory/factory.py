"""Plugin resolution and lifecycle helper for :class:`LongTermMemory` stores."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from agentship.memory import get_memory, resolve_memory_store

from .contracts import Embedder, LongTermMemory, validate_store_capabilities

if TYPE_CHECKING:
    from agentship.spec import LongTermMemorySpec


def check_long_term_store(spec: LongTermMemorySpec) -> None:
    """Resolve ``spec.store`` and verify its declared capabilities at build/load time."""
    if not spec.enabled:
        return
    override = get_memory()
    if override is not None:
        validate_store_capabilities(spec, override.capabilities, spec.store)
        return
    store_cls = resolve_memory_store(spec.store)
    validate_store_capabilities(spec, store_cls.capabilities, spec.store)


@asynccontextmanager
async def open_long_term_memory(
    spec: LongTermMemorySpec,
    *,
    conninfo: str | None = None,
    embedder: Embedder | None = None,
) -> AsyncIterator[LongTermMemory]:
    """Resolve, capability-check, yield, and close the configured :class:`LongTermMemory`."""
    override = get_memory()
    if override is not None:
        validate_store_capabilities(spec, override.capabilities, spec.store)
        yield override
        return

    store_cls = resolve_memory_store(spec.store)
    validate_store_capabilities(spec, store_cls.capabilities, spec.store)
    if hasattr(store_cls, "from_spec"):
        store: LongTermMemory = store_cls.from_spec(spec, conninfo=conninfo, embedder=embedder)
    else:
        store = store_cls(**spec.options)
    try:
        yield store
    finally:
        aclose = getattr(store, "aclose", None)
        if callable(aclose):
            await aclose()
