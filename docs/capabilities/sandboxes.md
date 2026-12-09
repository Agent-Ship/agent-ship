# Sandboxes

An agent that writes code needs somewhere to run it that is not the process holding its model
keys, its users' conversations and its teammates. Add a `sandbox:` block and the agent gets
`run_python` (and optionally `run_shell`) tools that execute in an isolated, throwaway
environment — under gVisor by default. The design is [ADR 0009](../decisions/0009-agent-sandboxes-on-gvisor.md).

## What it is

- **Code runs in the sandbox, the agent stays outside.** The model loop, credentials and state
  never enter the sandbox. Only the code the model wrote crosses the boundary, and only its exit
  code, stdout and stderr come back.
- **Secure by default.** `isolation` defaults to `gvisor`, `network` to `none`. Each call is a
  fresh `docker run --rm` with a read-only root filesystem (only `/tmp` is writable), all Linux
  capabilities dropped, `no-new-privileges`, the `nobody` user, and pids/memory/CPU limits. It is
  killed at `timeout_s`, and output past `max_output_bytes` is cut.
- **Isolation is a checked claim.** `isolation` is the weakest the agent accepts. If the backend,
  as configured, provides less, the build fails with a `CapabilityError`. For example, `runtime:
  runc` cannot satisfy `isolation: gvisor`. The docker backend also checks on first use that the
  daemon is reachable and the runtime is installed.
- **One sandbox per member.** In a team, each member that runs code declares its own sandbox in
  its own spec. A supervisor (`members:`) cannot declare one, because it routes and never
  executes. Members never share an execution environment, and nothing persists between calls.
- **Pluggable backends.** Backends register in the `agentship.sandboxes` entry-point group and
  implement `Sandbox.exec()`. The planned Kubernetes backend plugs in there without a core edit.

## Configuration

```yaml
name: analyst
engine: langgraph
model: openai/gpt-4o-mini
prompt: You answer data questions by writing and running Python.
sandbox:
  backend: docker          # or: subprocess (dev only — isolation: process)
  isolation: gvisor        # minimum accepted: process < container < gvisor < microvm
  # runtime: runsc         # default when isolation is gvisor; kata-* gives microvm
  image: python:3.13-slim
  tools: [run_python, run_shell]
  network: none            # or: bridge (calls then count as writes)
  timeout_s: 30
  memory: 256m
  cpus: 1.0
  pids_limit: 64
  max_output_bytes: 16384
```

A team puts the sandbox on the member that acts:

```yaml
# team.yaml — the supervisor routes; it has no sandbox
name: research-team
engine: langgraph
model: openai/gpt-4o-mini
members:
  - {name: analyst, ref: analyst.yaml, description: runs numbers in a sandbox}
  - {name: writer, ref: writer.yaml, description: writes the summary}
```

| Backend | Isolation | Use for |
|---|---|---|
| `docker` + `runtime: runsc` (default) | `gvisor` | local, CI, a single host |
| `docker` + `runtime: kata-*` | `microvm` | hosts with Kata Containers |
| `docker` + `isolation: container` | `container` | hosts without gVisor (shares the host kernel) |
| `subprocess` | `process` | offline tests and development only |
| `kubernetes` (follow-up) | `gvisor` | production on the self-hosted cluster |

### Installing gVisor locally

```bash
# Debian/Ubuntu — see https://gvisor.dev/docs/user_guide/install/
sudo apt-get install -y runsc && sudo runsc install && sudo systemctl restart docker
docker run --rm --runtime=runsc python:3.13-slim python -c "print('ok')"
```

## Python surface

```python
from agentship.sandbox import build_sandbox, sandbox_tools
from agentship.spec import SandboxSpec

sandbox = build_sandbox(SandboxSpec(), agent="analyst")  # gVisor via docker
result = await sandbox.run_python("print(6 * 7)")  # ExecResult(exit_code=0, stdout="42\n", ...)
tools = sandbox_tools(sandbox)  # [run_python] as agentship.tools.Tool
```

## How it is proven

- `packages/agentship-core/tests/test_sandbox.py` covers spec validation, the isolation gate, and
  the hardening flags the docker backend composes. It also covers the subprocess backend's exec,
  timeout, output cap and empty environment. On a host with Docker it checks a real container is
  non-root, read-only and offline. With `runsc` installed it also checks that code runs on
  gVisor's kernel and is killed at the timeout. Tests that need a runtime the host lacks are
  skipped.
- `packages/agentship-langgraph/tests/test_sandbox_tools.py` runs a scripted model's `run_python`
  call through the real ReAct loop and checks that the code ran in another process. It also builds
  a team in which only the member that declared a sandbox gets its tools.
- The conformance grid has a `sandbox` row. Engines that declare it must bind `run_python` and
  execute code. Engines that do not declare it must reject the block.

## Not yet

- A Kubernetes backend on `kubernetes-sigs/agent-sandbox`, using the gVisor RuntimeClass and warm
  pools, with Kyverno admission and Cilium default-deny egress around it.
- Stateful sessions, where files persist across calls within one run, plus file upload/download.
- Sandboxing local `stdio` MCP servers.
- Per-sandbox OTel spans.
- Experiments and evals over team variants, run in a sandboxed lower environment.
