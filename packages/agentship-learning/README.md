# agentship-learning

Continual learning for AgentShip agents: production traces become a versioned dataset, a
candidate spec revision is gated against the revision serving today, and promotion needs a
named human approval. Every step is in a ledger; rollback is one command.

```bash
pip install "agentship-sdk[learning]"   # or: pip install agentship-learning
agentship learn --help
```

See [`docs/capabilities/continual-learning.md`](../../docs/capabilities/continual-learning.md).
