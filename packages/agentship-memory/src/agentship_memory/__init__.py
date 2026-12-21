"""AgentShip memory contracts, short-term strategies, built-in stores, and conformance kit."""

from __future__ import annotations

from .conformance import (
    assert_capabilities_honest,
    assert_delete_removes_data,
    assert_round_trip,
    assert_tenant_and_user_isolation,
    run_long_term_conformance,
)
from .contracts import (
    ChatMessage,
    Embedder,
    FactExtractor,
    LongTermMemory,
    MemoryCapabilities,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    ShortTermMemory,
    Summarizer,
    validate_store_capabilities,
)
from .factory import check_long_term_store, open_long_term_memory
from .short_term import (
    SummarizingMemory,
    TokenBudgetMemory,
    WindowMemory,
    build_short_term_memory,
    estimate_tokens,
)
from .stores import (
    IN_MEMORY_STORE,
    MEMORY_TABLE,
    InMemoryStore,
    Mem0MemoryStore,
    PostgresMemoryStore,
    create_memory_table,
    memory_ddl,
)

__all__ = [
    "ChatMessage",
    "Embedder",
    "FactExtractor",
    "IN_MEMORY_STORE",
    "InMemoryStore",
    "LongTermMemory",
    "MEMORY_TABLE",
    "Mem0MemoryStore",
    "MemoryCapabilities",
    "MemoryRecord",
    "MemoryScope",
    "MemoryStatus",
    "PostgresMemoryStore",
    "ShortTermMemory",
    "Summarizer",
    "SummarizingMemory",
    "TokenBudgetMemory",
    "WindowMemory",
    "assert_capabilities_honest",
    "assert_delete_removes_data",
    "assert_round_trip",
    "assert_tenant_and_user_isolation",
    "build_short_term_memory",
    "check_long_term_store",
    "create_memory_table",
    "estimate_tokens",
    "memory_ddl",
    "open_long_term_memory",
    "run_long_term_conformance",
    "validate_store_capabilities",
]
