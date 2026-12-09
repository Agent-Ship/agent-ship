# Long-term memory

Remember user facts across sessions — scoped strictly to `(tenant_id, user_id)` — on self-hosted
Postgres + pgvector (or an in-memory store for tests and local runs), with zero managed cloud
memory dependencies.

## What you get

- **Cross-session recall.** Before every turn (`run()` and `stream()`), the engine recalls up to
  `memory.recall_limit` facts for `ctx.memory_scope` (`(tenant_id, user_id)`) and injects them as
  a system message. Session history stays scoped to `session_id`; long-term memory spans sessions.
- **Post-turn fact extraction.** After each completed turn, `LLMFactExtractor` extracts durable
  user facts (preferences, allergies, medications, profile details) and writes them under the same
  `(tenant_id, user_id)` scope. Set `extract: false` for read-only recall.
- **Tenant and user isolation.** Every `store`, `recall`, and `forget` call takes an explicit
  `scope: tuple[str, str]`. Both `InMemoryStore` and `PostgresMemoryStore` enforce
  `WHERE tenant_id = %s AND user_id = %s` and ignore any tenant/user fields on the input record.
- **Fail-open resilience.** A transient store or extraction error is logged, marked on the span,
  and swallowed so a memory outage never breaks a user's turn.
- **PHI-gated tracing.** `memory.recall` and `memory.write` spans always emit structural counts
  (`agentship.memory.store`, `agentship.memory.count`, `agentship.memory.limit`). Query text and
  stored fact content are emitted **only** when `observability.capture_content: true`.

## What we consume vs. what we build

| Concern | Who does it | Why |
|---|---|---|
| Vector storage & search | **Postgres + pgvector** (self-hosted) | Same Postgres instance as checkpoints; no managed cloud memory service. |
| Embeddings | **LiteLLM** (`litellm.aembedding`) | Provider-switchable (e.g. local Ollama or any OpenAI-compatible endpoint). |
| `Memory` port & scoping | **We build it** — vendor-free kernel | Keeps `agentship-core` independent of storage engines and enforces `(tenant_id, user_id)`. |
| Turn hooks & spans | **We build it** — `agentship-langgraph` | Integrates recall, extraction, and PHI-gated OTel spans into `run()` and `stream()`. |

## How to use it

Declare a `memory:` block in `agent.yaml`:

```yaml
name: care-assistant
model:
  id: openai/gpt-4o-mini
memory:
  enabled: true
  store: postgres          # "memory" (default, single-process) | "postgres"
  recall_limit: 5
  extract: true
  embedding_model: ollama/nomic-embed-text  # optional; omit for Postgres full-text search
  embedding_dimensions: 768
```

### Self-hosted Postgres + pgvector setup

Point `AGENT_SESSION_STORE_URI` at Postgres with the `pgvector` extension installed and run the
gated migration once:

```bash
export AGENT_SESSION_STORE_URI=postgresql://user:pass@host:5432/agentship
agentship db upgrade --allow-migrations   # applies 0003_agent_memories
```

Runtime code never runs DDL; if `agent_memories` is missing, `PostgresMemoryStore` fails fast with
a message pointing to `agentship db upgrade --allow-migrations`.

## Where the pieces live

- `agentship.memory.port` — `Memory`, `Embedder`, `FactExtractor`, `MemoryRecord`, `InMemoryStore`
- `agentship.memory.postgres` — `PostgresMemoryStore`, `memory_ddl`, `open_memory_store`
- `agentship.spec.MemorySpec` — `memory:` YAML block
- `agentship_cli.migrations` — `0003_agent_memories` migration
- `agentship_langgraph.memory` — `recall_for_turn`, `write_after_turn`, `LLMFactExtractor`
