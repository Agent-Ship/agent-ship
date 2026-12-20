# Memory (short-term & long-term)

AgentShip separates **short-term memory** (trimming or summarizing a single session's context window) from **long-term memory** (persisting durable user facts across sessions) in the dedicated `agentship-memory` package (`import agentship_memory`). `agentship-core` stays lightweight and holds only the declarative `memory:` spec block and the `agentship.memory_stores` plugin registry.

## Declarative YAML configuration

```yaml
name: care-assistant
engine: langgraph
model: openai/gpt-4o-mini
durability: checkpoint
memory:
  short_term:
    strategy: summarize   # window | tokens | summarize
    max_tokens: 8000
    keep_recent: 4
  long_term:
    store: postgres       # any registered agentship.memory_stores plugin (e.g. memory, postgres, mem0)
    recall_limit: 5
    extract: true
    embedding_model: ollama/nomic-embed-text
    options: {}
```

## Short-term memory (within a session)

Conversation storage stays in the LangGraph checkpointer (see [ADR 0003](../decisions/0003-langgraph-checkpointer-as-the-durability-substrate.md)). `ShortTermMemory.select(messages)` trims or summarizes the messages sent to the model on each turn without deleting history from the checkpoint:

| Strategy | Class | Behaviour |
|---|---|---|
| `window` | `WindowMemory` | Keeps leading system messages plus the last `max_turns` user turns. |
| `tokens` | `TokenBudgetMemory` | Keeps leading system messages plus the newest messages within `max_tokens`. |
| `summarize` | `SummarizingMemory` | When total tokens exceed `max_tokens`, summarizes older turns with the model and keeps the last `keep_recent` messages verbatim. |

## Long-term memory (across sessions)

`LongTermMemory` defines `add`, `search`, `get`, `list`, `update`, `delete`, and optional `history`, scoped by `MemoryScope(tenant_id, user_id, agent_id=None, session_id=None)`. Every built-in store enforces `(tenant_id, user_id)` isolation so one tenant or user can never read another's memories.

### Pluggable stores (`agentship.memory_stores`)

Stores register via Python entry points under `agentship.memory_stores`, matching `agentship.engines`, `agentship.observers`, and `agentship.voice_frameworks`. External packages can add a new vendor without editing `agentship-core`:

| Plugin name | Install extra | Extraction | Vector search | Bitemporal | History |
|---|---|---|---|---|---|
| `memory` | `agentship-memory` | AgentShip extractor | Yes (optional embedder) | Yes | Yes |
| `postgres` | `agentship-memory[postgres]` | AgentShip extractor | Yes (pgvector; FTS fallback) | Yes | No (`#115`) |
| `mem0` | `agentship-memory[mem0]` | Mem0 built-in (AgentShip skips its own) | Yes | No | Yes |

Each store declares a `MemoryCapabilities` object. If an `AgentSpec` requires a capability the selected store lacks (for example `require_bitemporal: true` on `mem0`, or `embedding_model` on a store with `vector_search=False`), agent loading fails fast with `CapabilityError`.

### Postgres schema and migration

The `postgres` store reads `AGENT_SESSION_STORE_URI` (or `long_term.options.uri`) and stores rows in `agent_memories`, created explicitly via:

```bash
agentship db upgrade --allow-migrations
```

`0003_agent_memories` enables `pgvector` when available on the Postgres server and creates `agent_memories` with `(tenant_id, user_id)` indexes and bitemporal columns (`recorded_at`, `valid_from`, `valid_to`, `supersedes`, `status`) reserved for issue `#115`.

## Conformance kit

`agentship_memory.run_long_term_conformance(store)` verifies any `LongTermMemory` implementation against four invariants:

1. **Round trip:** `add`, `get`, `list`, `update`, and `search` return the expected record.
2. **Tenant & user isolation:** reads across tenants or users return zero records.
3. **Hard delete:** `delete` removes records from `get`, `list`, and `search`.
4. **Honest capabilities:** declared `bitemporal` and `history` capabilities behave as claimed.

## PHI-safe observability

`recall_for_turn` and `write_after_turn` emit `memory.recall` and `memory.write` spans carrying only structural attributes (`agentship.memory.store`, `agentship.memory.count`, `agentship.memory.limit`) by default. Query text and recalled/written fact content are attached (`input.value` / `output.value`) **only** when `observability.capture_content` is `true`.
