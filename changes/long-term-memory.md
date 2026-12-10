### Added
- **Short- and long-term memory (`agentship-memory`)** (#114). Extracted memory into a dedicated
  `agentship-memory` package (`agentship_memory`) while keeping `agentship-core` lightweight with
  only `MemorySpec` and the `agentship.memory_stores` plugin registry.
  - **Short-term memory (within a session):** `ShortTermMemory` contract with `window`, `tokens`,
    and `summarize` strategies wired into `LangGraphEngine` without moving conversation storage
    off the LangGraph checkpointer (ADR 0003).
  - **Long-term memory (across sessions):** `LongTermMemory` contract (`add`, `search`, `get`,
    `list`, `update`, `delete`, optional `history`) scoped by `(tenant_id, user_id)` plus optional
    `agent_id`/`session_id`, declared `MemoryCapabilities` with build-time fail-fast checks, and
    bitemporal fields (`recorded_at`, `valid_from`, `valid_to`, `supersedes`, `status`, `as_of`)
    reserved for #115.
  - **Pluggable stores (`agentship.memory_stores`):** ships `memory` (in-process), `postgres`
    (`agentship-memory[postgres]`, pgvector + FTS fallback, `0003_agent_memories` migration), and
    `mem0` (`agentship-memory[mem0]`, using Mem0's own extraction).
  - **Conformance kit & PHI-gated observability:** reusable `run_long_term_conformance` suite
    covering tenant/user isolation, delete, round trip, and capability honesty, plus PHI-gated
    `memory.recall` and `memory.write` spans controlled by `observability.capture_content`.
