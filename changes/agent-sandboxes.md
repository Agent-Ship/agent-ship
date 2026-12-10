### Added
- **The sandbox seam: a place for an agent's generated code to run other than its own process.**
  `AgentSpec` gains a `sandbox:` block (`SandboxSpec`: backend, minimum `isolation`, image,
  network, timeout and resource limits — secure by default: gVisor, no network). `agentship.sandbox`
  adds the `Sandbox` seam (`exec(argv, stdin) → ExecResult`), the `agentship.sandboxes`
  entry-point registry, and `build_sandbox`, which refuses a backend weaker than the requested
  isolation (`process` < `container` < `gvisor` < `microvm`). A supervisor with `members` cannot
  declare a sandbox — each member that runs code declares its own. `EngineCapabilities.sandbox`
  (default `False`) makes an engine that does not bind sandboxes reject the block instead of
  silently dropping it. The `subprocess` backend (`isolation: process` only) covers offline tests.
- **A `docker` sandbox backend that runs each call under gVisor by default.** Every exec is a fresh
  `docker run --rm` with `--runtime runsc` (when `isolation: gvisor`), no network, a read-only root
  with only a `/tmp` tmpfs writable, all capabilities dropped, `no-new-privileges`, the `nobody`
  user, and pids/memory/CPU limits; output is capped and the container is killed by name at
  `timeout_s`. Its declared isolation follows the runtime (`runsc` → gvisor, `kata*` → microvm,
  otherwise container), so the gate rejects `runtime: runc` for a gVisor request. It drives the
  Docker CLI (no new dependency; `binary:` takes Podman) and reports a missing CLI, unreachable
  daemon or unregistered runtime as `SandboxUnavailable` instead of crashing.
- **Agents can now run the code they write in their sandbox.** A `sandbox:` block binds
  `run_python` (and optionally `run_shell`) as ordinary `Tool`s built by
  `agentship.sandbox.sandbox_tools`, so LangGraph converts, traces and confirms them like any
  other tool; with `network: bridge` they are marked side-effecting and so honour `confirm_writes`.
  LangGraph declares `EngineCapabilities.sandbox` and builds one sandbox per agent at build time —
  in a team, each member gets its own. The `sandbox` conformance cell proves the tool is bound and
  really executes code.
- **Sandboxes are documented.** [ADR 0009](decisions/0009-agent-sandboxes-on-gvisor.md) records
  why code-execution tools (not whole agents or every tool) are sandboxed, why Docker + gVisor
  locally and `kubernetes-sigs/agent-sandbox` on Kubernetes next; the
  [Sandboxes](capabilities/sandboxes.md) page covers the YAML, backends, isolation levels and
  team placement. `examples/sandboxed-team/` is a supervisor with a sandboxed analyst and an
  unsandboxed writer, and `skills/agentship-multi-agent/SKILL.md` teaches coding agents to author
  teams with one sandbox per code-running member.
