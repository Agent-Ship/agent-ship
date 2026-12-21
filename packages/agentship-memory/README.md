# agentship-memory

Short-term (within-session context selection) and long-term (cross-session fact storage) memory
contracts, built-in plugins (`memory`, `postgres`, `mem0`), and conformance suite for AgentShip.

```bash
pip install agentship-memory                # contracts + short-term + in-memory store
pip install "agentship-memory[postgres]"    # + Postgres/pgvector store
pip install "agentship-memory[mem0]"        # + Mem0 store
```
