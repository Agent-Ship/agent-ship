# 0009 — Agent sandboxes: a thin seam over Docker + gVisor locally, agent-sandbox on Kubernetes

**Status:** proposed · **Scope:** sandboxing (code execution for agents and multi-agent teams)

## Context

In a multi-agent system some members only talk (a supervisor that routes, a writer that drafts)
and some act: an analyst that runs pandas, a coder that runs tests, a researcher that runs a
scraper it just wrote. Today every AgentShip tool is a Python callable that `Tool.run()` executes
**in the agent's own process** — the process that holds the model keys, the tenants'
conversations, the checkpointer connection and, in a team, every sibling member. Model-written
code cannot run there. Prompt injection turns "run this analysis" into "read the environment and
post it somewhere", and a buggy loop takes the whole service down with it.

So the question is *where an agent's actions execute*, and the answer has to work in three places:
a laptop, CI, and the self-hosted Kubernetes stack the project targets (AWS AgentCore and other
hosted sandboxes are ruled out on cost and control).

Options considered:

1. **Sandbox the whole agent** — run each agent (model loop included) in its own pod. That is
   already how the stack deploys agents (one Deployment per agent behind agentgateway/A2A), and it
   isolates agents *from each other*, but the loop still needs its model keys and its tools still
   run next to them. It isolates the wrong boundary for code execution.
2. **Sandbox every tool call** — wrap `Tool.run()` so arbitrary Python callables run remotely.
   Callables are not portable (closures, clients, credentials), and most native tools (HTTP,
   search) are not what needs isolating.
3. **Sandbox the code-execution tools** — give an agent an explicit `sandbox:` and bind
   `run_python` / `run_shell` tools whose work happens in an isolated environment. The model loop,
   keys and state stay in the agent; only the untrusted code crosses the boundary.
4. **Hosted sandboxes** (E2B, Modal, Daytona, AgentCore Code Interpreter) — fine products, but each
   is a per-second bill and a third party holding the code and data; the owner wants full control.
5. **Write our own isolation** (seccomp profiles, namespaces, a controller). This is exactly what
   ADR 0001 forbids.

Within option 3 the isolation technology matters. Plain containers share the host kernel; a
kernel exploit is a container escape. **gVisor** (`runsc`) interposes a user-space kernel, so
sandboxed code never makes a syscall against the host kernel — the isolation GKE Sandbox, Modal
and the Kubernetes SIG `agent-sandbox` project use. **Kata / Firecracker** microVMs are stronger
still and cost more per sandbox. On Kubernetes, `kubernetes-sigs/agent-sandbox` (Apache-2.0)
already provides a `Sandbox` CRD, warm pools, a router and a Python client
(`k8s-agent-sandbox`) for exactly this workload; `llm-sandbox` (MIT) wraps Docker/Podman/K8s.

## Decision

**Option 3, behind a thin seam, integrating the isolation rather than building it.**

- **The seam.** `agentship.sandbox.Sandbox` has one abstract method, `exec(argv, stdin)`, and one
  declared property, `isolation` (`process` < `container` < `gvisor` < `microvm`). Backends
  register in the `agentship.sandboxes` entry-point group. `run_python` and `run_shell` are
  defined once on top of `exec`.
- **The spec.** An agent opts in with a `sandbox:` block. `isolation` is the *minimum* it accepts
  and defaults to `gvisor`; `build_sandbox()` refuses a backend that, as configured, provides less
  (a `CapabilityError` at build — `docker` with `runtime: runc` never silently satisfies
  `isolation: gvisor`). Engines declare `EngineCapabilities.sandbox`; one that does not bind
  sandbox tools rejects the block. A conformance cell proves the LangGraph claim.
- **Per member, not per team.** The sandbox belongs to the agent that runs code. A supervisor with
  `members:` cannot declare one (it routes; nothing would call the tools) — each member that
  executes code declares its own, so members never share an execution environment. Every call
  starts from a fresh environment; nothing persists between calls.
- **Shipped backends.**
  - `docker` — `docker run --rm` per call, under `runsc` by default, with no network, a read-only
    root filesystem (only a 64 MiB `/tmp` tmpfs is writable), all capabilities dropped,
    `no-new-privileges`, the `nobody` user, and pids/memory/CPU limits; killed by name at the
    timeout. It drives the CLI, so core gains no dependency and Podman works via `binary:`.
  - `subprocess` — a child process with an empty environment, a throwaway directory and rlimits.
    It isolates nothing, declares `process`, and is only accepted under `isolation: process`
    (offline tests, local dev).
- **Kubernetes (follow-up, not in this slice).** A `kubernetes` backend that drives
  `kubernetes-sigs/agent-sandbox` through `k8s-agent-sandbox`: a `SandboxTemplate` with
  `runtimeClassName: gvisor`, warm pools for latency, the agent-sandbox router for exec. Around
  it, the rest of the self-hosted stack does what it already does: Kyverno admits only sandbox
  pods that use the gVisor RuntimeClass, run as non-root and mount no service-account token;
  Cilium network policy default-denies sandbox egress (allow-listing per agent when `network` is
  opened); KEDA/warm pools absorb bursts; OTel spans carry the sandbox id. We consume the CRD and
  its client; we do not write a controller.
- **Not chosen now:** `llm-sandbox` as a dependency. Its Docker backend is what `docker` does in
  ~100 lines without a client library, and on Kubernetes agent-sandbox is the better-fitting,
  SIG-owned project. If a session/stateful mode is needed later, re-evaluate both.

## Consequence

- Model-written code no longer has to run in the agent process; an agent author gets that by
  adding three lines of YAML, and the default demands gVisor.
- The isolation claim is checked, not trusted: the build refuses a weaker backend, the engine
  capability gate refuses an engine that would drop the block, and the docker backend's
  preflight refuses a host without the requested runtime.
- gVisor is defence in depth, not a proof. It shrinks the kernel attack surface; it does not stop
  a sandbox with `network: bridge` from exfiltrating what it was given. That is why networked
  sandbox calls are marked side-effecting (they go through the exactly-once ledger and, with
  `confirm_writes`, human approval) and why production egress belongs to Cilium.
- Per-call containers cost a cold start (≈0.3–1 s under runsc); stateful sessions and warm pools
  are the Kubernetes backend's job.
- A future contributor must not: run sandbox code in-process "for speed", let a backend report a
  stronger `isolation` than its configuration provides, or share one sandbox across team members.
- Experiments and evals over variants of a team (prompts / models / members), the original
  motivation, build on this: a lower-environment run is safe to automate only once agents' actions
  are contained. They are tracked as follow-ups, not part of this decision.
