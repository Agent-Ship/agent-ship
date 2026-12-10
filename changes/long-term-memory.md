### Added
- **PHI-gated memory spans, capability page, and ADR 0015** (#114). `recall_for_turn` and
  `write_after_turn` now emit `memory.recall` and `memory.write` spans carrying safe structural
  attributes (`agentship.memory.store`, `agentship.memory.count`, `agentship.memory.limit`) by
  default and gating query/fact content strictly on `observability.capture_content`. Added
  `docs/capabilities/memory.md` and `docs/decisions/0015-self-hosted-long-term-memory-port.md`.
- **LangGraph long-term memory wiring** (#114). When `memory:` is enabled on an `AgentSpec`,
  `LangGraphEngine` now recalls relevant facts for `ctx.memory_scope` before each turn (`run` and
  `stream`) and extracts/persists durable user facts after completed turns, failing open on store
  or extraction errors.
- **Postgres + pgvector memory store and `0003_agent_memories` migration** (#114). Added
  `PostgresMemoryStore` and `open_memory_store` behind the `Memory` port, using pgvector cosine
  similarity when an `Embedder` is configured and Postgres full-text ranking otherwise, with
  strict `(tenant_id, user_id)` SQL scoping and gated DDL under `agentship db upgrade`.
- **Long-term memory port, in-memory store, and `memory:` spec block** (#114). Added the
  vendor-free `Memory` port (`store`, `recall`, `forget`), `MemoryRecord` (with optional
  bitemporal fields reserved for #115), `InMemoryStore` partitioned strictly by
  `(tenant_id, user_id)`, and the declarative `MemorySpec` block on `AgentSpec`.
