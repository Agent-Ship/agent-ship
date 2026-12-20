# Memory (short-term)

AgentShip agents keep their conversation in the LangGraph checkpointer (ADR 0003), but nothing
in core used to trim what is sent to the model — long sessions grew without bound.
`agentship-memory` adds a declarative `memory.short_term` block that selects what the model
actually sees on each turn, without mutating the checkpointed history.

## YAML

```yaml
memory:
  short_term:
    strategy: summarize   # window | tokens | summarize
    max_turns: 20         # window: keep the last N turns
    max_tokens: 8000      # tokens/summarize: budget for the selected context
    keep_recent: 4        # summarize: always keep the newest N messages verbatim
```

## Strategies

| Strategy | Behavior |
|---|---|
| `window` | System messages plus the last `max_turns` user/assistant turns. |
| `tokens` | System messages plus the newest messages fitting `max_tokens` (estimated). |
| `summarize` | Older turns are condensed by the agent's own model into a recap; the newest `keep_recent` messages stay verbatim. |

## Guarantees

- The checkpointer still stores the full conversation — trimming is read-time only, so
  `resume` and time-travel see complete history.
- The internal summarizer call is tagged `agentship:internal`/`langsmith:nostream` and never
  leaks into streamed replies.
- Contracts live in `agentship-memory` (`ChatMessage`, `ShortTermMemory`, `Summarizer`,
  `WindowMemory`, `TokenBudgetMemory`, `SummarizingMemory`); the engine depends on the
  contracts, never on a vendor.
