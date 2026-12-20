# agentship-memory

Short-term memory contracts and strategies for AgentShip: within a session, the thread's
messages are trimmed to fit the model's context — by window, token budget, or model
summarization. Conversation storage itself stays in the LangGraph checkpointer (ADR 0003).

```bash
pip install agentship-memory
```

```yaml
memory:
  short_term: {strategy: summarize, max_tokens: 8000, keep_recent: 4}
```
