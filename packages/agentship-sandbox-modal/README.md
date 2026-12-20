# agentship-sandbox-modal

Runs an AgentShip agent's generated code in a [Modal](https://modal.com) sandbox. For
development, evals and GPU workloads — production user data stays on self-hosted runners
(see the design doc in the AgentShip Notion space).

```yaml
sandbox:
  runner: modal
  isolation: gvisor
  network: none          # enforced with block_network=True
  timeout_s: 30
  options:
    image: python:3.13-slim
    app_name: agentship-sandbox
    # gpu: "T4"          # optional, for evals/RL workloads
    # region: eu         # optional
```

Auth: standard Modal credentials (`MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` or `~/.modal.toml`)
in the runner process. They are never passed into the sandbox — `verify_runner` proves it.
