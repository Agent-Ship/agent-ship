### Added
- **Stateful sandbox sessions and file I/O.** `sandbox: session: true` keeps one persistent
  environment per conversation (keyed by the tenant/agent/session triple from the run context)
  instead of a fresh one per call: files written by one call are visible to later ones, as in
  ChatGPT's and Claude's code execution. Sessions are idle-reaped at `session_ttl_s` (default
  30 min, the crash-safe backstop) and `close` is final — executing on a closed session raises.
  New spec fields: `session`, `session_ttl_s`, `max_file_bytes` (10 MiB default per-file cap).
  A spec requiring sessions fails the build on a runner that cannot provide them.
- **File transfer, implemented once for every runner.** `SandboxSession` adds host-side
  `put_file`/`get_file`/`list_files` — base64 over the exec channel, so runners only implement
  `exec` and `close`. Paths are contained to the workdir (no `..` escapes); content is untrusted,
  size-capped bytes, never executed. All four runners support sessions: `docker` (a detached
  container + `docker exec`, with a `/work` tmpfs), `kubernetes` (the Sandbox CR's pod stays up;
  adds a `/work` emptyDir), `modal` (the sandbox stays up) and `subprocess` (a persistent temp
  dir). Timeouts inside sessions are enforced by `timeout` *inside* the environment, because
  killing the client side would strand the sandboxed process.
- **Model-facing file tools.** `write_file`, `read_file`, `list_files` join `run_python`/
  `run_shell` in `sandbox.tools`, sharing the conversation's session.
- **Conformance kit gains three session checks** (run when `session: true`): persistence across
  calls, isolation between concurrent sessions, and binary file roundtrip plus exec-after-close
  refusal. The docker runner passes all seven checks live.
