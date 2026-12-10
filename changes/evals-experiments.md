### Added
- **`agentship-eval` package (`import agentship_eval`, `agentship-sdk[eval]`).** Moves offline
  evaluation and experiments out of `agentship-core` into a dedicated lockstep package:
  - Content-addressed `.jsonl`/`.yaml` datasets (`EvalCase`, `EvalDataset`, `load_dataset`).
  - Plugin-based `Scorer` protocol and `SCORERS` registry discovered via the `agentship.scorers`
    entry-point group (built-in `contains`, `exact`, `regex`, `json_fields`, `llm_judge`), so
    external scorers (e.g. Kitaru, RAGAS) plug in without core or eval edits.
  - Offline runner (`run_eval`, `RunOutcome`, `EvalReport`) backed by `build_agent` +
    `RecordingObserver`, runnable offline on `echo` or custom runners.
  - Baseline-vs-variant experiments (`VariantOverride`, `MemberOverride`, `run_experiment`,
    `ExperimentReport`) supporting prompt, model, `ModelParams`, and multi-agent team overrides.
- **`agentship eval` CLI command (`agentship-cli`).** Lazily imports `agentship_eval` (failing
  with a `pip install "agentship-sdk[eval]"` hint when absent) and supports `--dataset`,
  `--scorer`, `--judge-spec`, `--variants`, `--format table|json`, `--output`, and
  `--min-pass-rate` CI gating.
- **Capability docs (`docs/capabilities/evals-and-experiments.md`).** Documents `agentship-eval`,
  `agentship.scorers` plugins, `agentship eval`, and updated OTel GenAI spans in
  `docs/capabilities/observability.md`.

### Changed
- **Observability spans now follow OpenTelemetry GenAI semantic conventions.** Root agent spans are
  named `invoke_agent <name>` (`gen_ai.operation.name=invoke_agent`, `gen_ai.agent.name`,
  `gen_ai.conversation.id`), tool spans are named `execute_tool <name>` (with gated
  `gen_ai.tool.call.arguments` and `gen_ai.tool.call.result`), and model spans emit
  `gen_ai.provider.name` alongside `gen_ai.system`. Legacy `agentship.*`, `thread_id`, and
  `gen_ai.system` attributes remain emitted during the transition, and `TraceView` accepts both
  GenAI and legacy span names.
