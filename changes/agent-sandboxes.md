### Added
- **Agents can run the code they write in a sandbox, never in their own process.** A `sandbox:`
  block (`SandboxSpec`: `runner`, minimum `isolation`, `tools`, `network`, `timeout_s`, `memory`,
  `max_output_bytes`, runner `options`) binds `run_python` and optionally `run_shell` as ordinary
  tools. Defaults are secure: Docker under gVisor, no network. Core keeps only the spec block,
  `EngineCapabilities.sandbox` and a lookup; a supervisor with `members` cannot declare one.
- **New package `agentship-sandbox` (`pip install agentship-sdk[sandbox]`).** It holds the
  `Runner` contract, `build_runner` (refuses a runner weaker than the requested isolation —
  `process` < `container` < `gvisor` < `microvm` — or one that cannot honour `network: none`),
  the tools, and two runners: `docker` (fresh locked-down `docker run --rm` per call, `runsc` by
  default) and `subprocess` (offline tests only). Runners are plugins in the
  `agentship.sandbox_runners` entry-point group, so E2B, OpenSandbox or Kubernetes agent-sandbox
  plug in without a core edit. `agentship_sandbox.conformance.verify_runner` is the kit every
  runner must pass: honest isolation, network off by default, timeout, no host secrets.
- **Docs.** The [Sandboxes](capabilities/sandboxes.md) page, `examples/sandboxed-team/` (a
  supervisor with a sandboxed analyst and an unsandboxed writer), and
  `skills/agentship-multi-agent/SKILL.md` for coding agents.
