### Added
- **Documentation for OTel GenAI traces, evals, and experiments (`docs/capabilities/`).** Added
  `docs/capabilities/evals-and-experiments.md`, wired it into `mkdocs.yml`, and updated
  `docs/capabilities/observability.md` for `invoke_agent` / `chat` / `execute_tool` spans.
- **Baseline-vs-variant experiments (`agentship.eval.experiment` & `agentship eval --variants`).**
  Compare prompt, model, `ModelParams`, and multi-agent `members` overrides against a baseline spec
  on the same dataset (offline on `echo` or any engine), reporting pass-rate/cost/latency deltas
  and per-case improvements/regressions.
- **`agentship eval` CLI command (`agentship-cli`).** Runs any agent YAML spec against a `.jsonl`
  or `.yaml` dataset offline or in CI with `--scorer`, `--judge-spec`, `--format table|json`,
  `--output`, and `--min-pass-rate` exit-code gating.
- **Built-in eval scorers and LLM-judge hook (`agentship.eval.scorers`).** Adds `exact`, `regex`,
  `json_fields` (supporting raw or markdown-fenced JSON), and `llm_judge` (accepting either a
  sync/async callable or a judge `AgentSpec` run through `build_agent`, failing closed on
  unparseable output).
- **Offline evaluation dataset and runner (`agentship.eval`).** Adds immutable, content-addressed
  datasets (`.jsonl` and `.yaml`), an offline runner (`run_eval`) backed by `build_agent` +
  `RecordingObserver` (working on `echo` and fake providers with zero new kernel dependencies),
  the pluggable `Scorer` protocol (`contains` built in), and structured reports with pass-rate
  threshold checks.

### Changed
- **Observability spans now follow OpenTelemetry GenAI semantic conventions.** Root agent spans are
  named `invoke_agent <name>` (carrying `gen_ai.operation.name=invoke_agent`, `gen_ai.agent.name`,
  and `gen_ai.conversation.id`), tool spans are named `execute_tool <name>` (carrying
  `gen_ai.tool.call.arguments` and `gen_ai.tool.call.result` when `capture_content` is enabled),
  and model spans emit `gen_ai.provider.name` alongside `gen_ai.system` so Jaeger, Phoenix, and
  Langfuse render agent and tool spans natively. Legacy `agentship.*`, `thread_id`, and
  `gen_ai.system` attributes remain emitted during the transition, and `TraceView` accepts both
  GenAI and legacy span names.
