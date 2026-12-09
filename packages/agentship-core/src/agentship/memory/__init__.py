"""Cross-session long-term memory port and built-in stores."""

from __future__ import annotations

from .port import (
    IN_MEMORY_STORE,
    Embedder,
    FactExtractor,
    InMemoryStore,
    Memory,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    current_memory,
    get_memory,
)
from .postgres import (
    MEMORY_TABLE,
    PostgresMemoryStore,
    create_memory_table,
    memory_ddl,
    open_memory_store,
)

__all__ = [
    "Embedder",
    "FactExtractor",
    "IN_MEMORY_STORE",
    "InMemoryStore",
    "MEMORY_TABLE",
    "Memory",
    "MemoryRecord",
    "MemoryScope",
    "MemoryStatus",
    "PostgresMemoryStore",
    "create_memory_table",
    "current_memory",
    "get_memory",
    "memory_ddl",
    "open_memory_store",
]
