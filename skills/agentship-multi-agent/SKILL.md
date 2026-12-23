---
name: agentship-multi-agent
description: Author, sandbox, and verify AgentShip multi-agent systems (supervisor + members, A2A, sandboxed code execution). Use when a team asks a coding agent (Claude Code, Codex, Cursor, Devin) to build or change an AgentShip agent or team, give an agent the ability to run code safely, or check that a team's YAML is valid before it ships.
---

# Building AgentShip multi-agent systems

AgentShip agents are YAML specs (`AgentSpec`) run by an engine (normally `langgraph`). A team is a
supervisor spec with `members:`; members are inline prompts, `ref:` to another agent YAML, or
`a2a:` remote agents. Read `docs/capabilities/multi-agent.md` and
`docs/capabilities/sandboxes.md` in the AgentShip repo before inventing structure.

## 1. Shape the team

- One file per member that has its own tools, model or sandbox; reference it with `ref:`.
  Use inline `prompt:` members only for talk-only specialists.
- Give every member a one-line `description:` — the supervisor's classifier routes on it.
- The supervisor only routes. Never give it `tools:` or `sandbox:` (a supervisor with a
  `sandbox:` is rejected at load).
- Keep secrets out of YAML: models read provider keys from the environment.

```yaml
# team.yaml
name: research-team
engine: langgraph
model: openai/gpt-4o-mini
members:
  - {name: analyst, ref: analyst.yaml, description: runs numbers by executing Python}
  - {name: writer, ref: writer.yaml, description: writes the final answer in prose}
```

## 2. Sandbox every member that runs code

Any member that executes model-written code gets its **own** `sandbox:` block. Never write a
native tool that `exec`s or `subprocess`es model output in the agent process.

```yaml
# analyst.yaml
name: analyst
engine: langgraph
model: openai/gpt-4o-mini
prompt: Answer by writing Python, running it with run_python, and reporting what it printed.
sandbox:
  isolation: gvisor        # default; build fails if the host cannot provide it
  tools: [run_python]      # add run_shell only if the member needs it
  network: none            # default; opening it makes every call a confirmable write
  timeout_s: 20
```

Rules:
- Keep `isolation: gvisor` (the default). Lower it to `container` only on a host without gVisor,
  and say so in the PR. Use `runner: subprocess` + `isolation: process` + `network: bridge`
  **only in tests**.
- Keep `network: none` unless the task truly needs egress; if it does, also set
  `confirm_writes: true` on that member.
- Each call starts from a fresh filesystem: tell the model in its prompt to do the whole job in
  one program.
- If the host lacks gVisor: `sudo runsc install && sudo systemctl restart docker`. If Docker Hub
  rate-limits, set `options: {image: mirror.gcr.io/library/python:3.13-slim}`.

## 3. Verify before you hand it back

```bash
agentship verify --agents-dir <dir-with-the-yaml>    # spec + capability gates, offline
agentship run <dir>/team.yaml --input "..."           # needs the model's API key
```

For a test, patch the model and use the subprocess runner so it runs anywhere:

```python
import agentship_langgraph.models as models_module
from agentship.spec import AgentSpec, SandboxSpec
from agentship_langgraph.engine import LangGraphEngine

spec = AgentSpec(
    name="analyst",
    engine="langgraph",
    model="x",
    sandbox=SandboxSpec(runner="subprocess", isolation="process", network="bridge"),
)
monkeypatch.setattr(models_module, "resolve_model", lambda *a, **k: scripted_model)
compiled = LangGraphEngine().build(spec)
assert "run_python" in compiled.bound_tools
```

## 4. Don't

- Don't claim an isolation level the runner does not provide, or catch the `CapabilityError`
  that says so.
- Don't share one sandbox across members, and don't sandbox the supervisor.
- Don't call a sandbox SDK from agent code. A new runner is an `agentship.sandbox_runners`
  plugin that passes `agentship_sandbox.conformance.verify_runner`.
- Experiments and evals over team variants are not built yet. Don't fake them with ad-hoc
  scripts in the repo; open or link the tracking issue instead.
