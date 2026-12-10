# 0015 — Self-hosted long-term memory port (Postgres + pgvector)

**Status:** accepted · **Scope:** 0.3.0 / long-term memory (#114); forward-compatible with #115

## Context

Conversation checkpoints (`session_id`) preserve messages inside a single session, but a user who
opens a new session starts from zero. Per ADR 0010 (self-hosted, CNCF-first roadmap), AgentShip
cannot depend on managed cloud memory services (Bedrock AgentCore Memory, Vertex Memory Bank, or
hosted Zep/Mem0 clouds). At the same time, downstream healthcare deployments (e.g. HealthLogue)
store sensitive clinical facts in memory and require:

1. Strict `(tenant_id, user_id)` isolation — never keyed on `session_id`.
2. Zero leakage of memory content into OpenTelemetry traces unless `capture_content: true`.
3. A non-breaking upgrade path to longitudinal/bitemporal memory (#115: valid-time, record-time,
   corrections, and supersession) in 0.4.0.

## Decision

1. **Vendor-free kernel port (`agentship.memory.port`).** Define `Memory`, `Embedder`, and
   `FactExtractor` protocols plus `MemoryRecord` in `agentship-core` with zero third-party
   dependencies. Every `Memory` method accepts an explicit `scope: tuple[str, str]`
   (`ctx.memory_scope`), and implementations overwrite `tenant_id`/`user_id` from `scope` so a
   record cannot spoof another caller.
2. **Two self-hosted backends.** Ship `InMemoryStore` (default, for tests and local runs) and
   `PostgresMemoryStore` (self-hosted Postgres + pgvector, using cosine distance `<=>` when an
   embedder is configured and Postgres full-text search `to_tsvector`/`ts_rank_cd` as fallback).
   Schema creation lives solely in `agentship db upgrade --allow-migrations` (`0003_agent_memories`).
3. **Engine wiring + PHI-gated spans.** `LangGraphEngine` recalls before turns and extracts facts
   after completed turns in both `run()` and `stream()`, failing open on store/extractor errors.
   Each operation emits `memory.recall` / `memory.write` spans carrying only structural attributes
   (`agentship.memory.store`, `agentship.memory.count`, `agentship.memory.limit`) by default;
   `input.value` / `output.value` are emitted only when `capture_content: true`.
4. **Forward-compatible extension points for #115 (bitemporal memory).** `MemoryRecord` and the
   `agent_memories` table already include:
   - `recorded_at` (record-time / transaction-time, UTC),
   - `valid_from` and `valid_to` (valid-time interval),
   - `supersedes` (nullable FK/id of the prior record this record replaces),
   - `status` (`"active"` | `"superseded"` | `"retracted"`),
   - `recall(..., as_of: datetime | None = None, include_superseded: bool = False)`.

   Issue #115 can add conflict detection, supersession writes, and point-in-time queries on top of
   this exact port and table without a breaking interface change or table rewrite.

## Consequence

- Any self-hosted Postgres instance with `pgvector` serves checkpoints, idempotency ledger, and
  long-term memory from one database (`AGENT_SESSION_STORE_URI`).
- Future contributors must never key long-term memory on `session_id`, never run DDL at request
  time, and never emit memory query or fact content onto spans when `capture_content` is `False`
  (enforced by `test_memory_port.py`, `test_memory_postgres.py`, `test_memory_wiring.py`, and
  `test_memory_spans.py`).
