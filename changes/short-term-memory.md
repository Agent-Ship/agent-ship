### Short-term memory (window, tokens, summarize)

New `agentship-memory` package with a `ShortTermMemory` contract and three built-in strategies
(`window`, `tokens`, `summarize`) selectable via `memory.short_term` in agent YAML. The
LangGraph engine trims or summarizes the context sent to the model while the checkpointer
keeps the full history, so long sessions no longer grow the prompt without bound.
