# agentship-sandbox

Runs an AgentShip agent's generated code outside the agent's process. Core keeps only the
`sandbox:` spec block (`SandboxSpec`) and the lookup; this package holds the rest:

- `Runner` — the contract: `exec(argv, stdin) -> ExecResult` and a declared `isolation` level.
- `RUNNERS` / `build_runner` — runner plugins under the `agentship.sandbox_runners` entry-point
  group, and the check that refuses a runner weaker than the spec asks for.
- `sandbox_tools` / `bind_tools` — `run_python` and `run_shell` as ordinary AgentShip tools.
- `agentship_sandbox.conformance` — the kit every runner must pass.
- Runners: `subprocess` (offline tests, `isolation: process`) and `docker` (gVisor by default).

A new runner subclasses `Runner` and registers one entry point:

```toml
[project.entry-points."agentship.sandbox_runners"]
e2b = "my_package.e2b:E2BRunner"
```

See `docs/capabilities/sandboxes.md`.
