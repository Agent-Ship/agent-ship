# Sandboxes

An agent that writes code needs somewhere to run it that is not the process holding its model
keys, its users' conversations and its teammates. Add a `sandbox:` block and the agent gets
`run_python` (and optionally `run_shell`) tools that execute in an isolated, throwaway
environment — under gVisor by default.

```bash
pip install "agentship-sdk[sandbox]"   # agentship-langgraph already depends on it
```

## What it is

- **Code runs in the sandbox, the agent stays outside.** The model loop, credentials and state
  never enter the sandbox. Only the code the model wrote crosses the boundary, and only its exit
  code, stdout and stderr come back.
- **Secure by default.** `runner` defaults to `docker`, `isolation` to `gvisor`, `network` to
  `none`. Each call starts fresh, is killed at `timeout_s`, and output past `max_output_bytes`
  is cut.
- **Isolation is a checked claim.** `isolation` is the weakest the agent accepts. If the runner,
  as configured, provides less, the build fails with a `CapabilityError`; nothing falls back
  silently. A runner that cannot cut the network refuses `network: none` the same way.
- **One sandbox per member.** In a team, each member that runs code declares its own sandbox. A
  supervisor (`members:`) cannot declare one, because it routes and never executes.
- **Runners are plugins.** Core holds only `SandboxSpec` and a lookup. The `agentship-sandbox`
  package holds the `Runner` contract, the tools and the shipped runners, and discovers others
  through the `agentship.sandbox_runners` entry-point group.

## Configuration

```yaml
name: analyst
engine: langgraph
model: openai/gpt-4o-mini
prompt: You answer data questions by writing and running Python.
sandbox:
  runner: docker           # any registered runner; subprocess is for tests
  isolation: gvisor        # minimum accepted: process < container < gvisor < microvm
  tools: [run_python, run_shell]
  network: none            # or: bridge (calls then count as writes)
  timeout_s: 30
  memory: 256m
  max_output_bytes: 16384
  options:                 # validated by the runner
    image: python:3.13-slim
    # runtime: runsc       # default when isolation is gvisor; kata-* gives microvm
    cpus: 1.0
    pids_limit: 64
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

| Runner | Isolation | Use for |
|---|---|---|
| `docker` (default, `runtime: runsc`) | `gvisor` | local, CI, a single host |
| `docker` + `runtime: kata-*` | `microvm` | hosts with Kata Containers |
| `docker` + `isolation: container` | `container` | hosts without gVisor (shares the host kernel) |
| `subprocess` | `process` | offline tests only; needs `network: bridge` |
| `modal` (`agentship-sandbox-modal`) | `gvisor` | dev, evals and GPU jobs on Modal credits; needs `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` |

The `docker` runner runs `docker run --rm` with a read-only root (only a `/tmp` tmpfs is
writable), all capabilities dropped, `no-new-privileges`, the `nobody` user and pids/memory/CPU
limits. It drives the CLI, so `options.binary: podman` works, and reports a missing daemon or
runtime as `SandboxUnavailable`.

### Installing gVisor locally

```bash
# Debian/Ubuntu — see https://gvisor.dev/docs/user_guide/install/
sudo apt-get install -y runsc && sudo runsc install && sudo systemctl restart docker
docker run --rm --runtime=runsc python:3.13-slim python -c "print('ok')"
```

## Python surface

```python
from agentship.spec import SandboxSpec
from agentship_sandbox import build_runner, sandbox_tools

runner = build_runner(SandboxSpec(), agent="analyst")  # docker under gVisor
result = await runner.run_python("print(6 * 7)")  # ExecResult(exit_code=0, stdout="42\n", ...)
tools = sandbox_tools(runner)  # [run_python] as agentship.tools.Tool
```

## Writing a runner

Subclass `agentship_sandbox.Runner`: declare `isolation`, implement `exec(argv, stdin)`, and put
runner settings in an `Options` pydantic model. Register it and run the conformance kit:

```toml
[project.entry-points."agentship.sandbox_runners"]
e2b = "my_package.e2b:E2BRunner"
```

```python
from agentship_sandbox.conformance import verify_runner

await verify_runner(SandboxSpec(runner="e2b", isolation="microvm"))
```

The kit checks that the runner's isolation claim holds, that code cannot reach the network
under the default `network: none`, that a runaway call is killed at `timeout_s`, and that the
agent's environment variables are not visible inside.

## How it is proven

- `packages/agentship-sandbox/tests/` covers plugin lookup, the isolation and network checks,
  the tools, and the docker hardening flags. The subprocess runner passes the conformance kit
  everywhere; a plain container and gVisor pass it on hosts that have them (skipped otherwise).
- `packages/agentship-core/tests/test_sandbox_spec.py` covers the spec block and engine gate.
- `packages/agentship-langgraph/tests/test_sandbox_tools.py` runs a scripted model's `run_python`
  call through the real ReAct loop and checks that only sandboxed team members get the tools.
- The conformance grid's `sandbox` row: engines that declare it must bind `run_python` and
  execute code; engines that do not must reject the block.

## Not yet

- A Kubernetes runner on `kubernetes-sigs/agent-sandbox`, with gVisor pods, Kyverno and Cilium.
- Stateful sessions, where files persist across calls within one run, plus file upload/download.
- Sandboxing local `stdio` MCP servers.
- Per-sandbox OTel spans.
- Experiments and evals over team variants, run in a sandboxed lower environment.

## Sessions and files

By default every call starts from a fresh filesystem. With `session: true`, the agent keeps one
persistent environment per conversation — files written in one call are visible to later calls,
the shape ChatGPT and Claude use for their code execution:

```yaml
sandbox:
  session: true
  session_ttl_s: 1800      # idle sessions are destroyed after this; also the crash backstop
  max_file_bytes: 10485760 # per-file cap for transfer in and out
  tools: [run_python, write_file, read_file, list_files]
```

- The session key is the run context's tenant/agent/session triple, so two concurrent
  conversations never share a filesystem — even for the same agent.
- `write_file` / `read_file` / `list_files` let the model manage files in the session's working
  directory; the host application can push input files in and pull artifacts out through the
  same `SandboxSession` API (`put_file` / `get_file`).
- Everything coming back out is untrusted input: size-capped bytes, never executed, paths
  contained to the workdir.
- A runner must declare session support; a `session: true` spec on one that cannot fails the
  build. All four shipped runners support sessions.
