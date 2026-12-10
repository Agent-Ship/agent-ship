# agentship-eval

Offline evaluation and baseline-vs-variant experiments for AgentShip specs.

- **Datasets (`agentship_eval.dataset`):** Immutable, content-addressed `.jsonl` and `.yaml` datasets.
- **Scorers (`agentship_eval.scorers`):** `Scorer` protocol, `agentship.scorers` entry-point registry, and built-in scorers (`contains`, `exact`, `regex`, `json_fields`, `llm_judge`).
- **Runner (`agentship_eval.runner`):** `run_eval()` backed by `build_agent` + `RecordingObserver`, runnable offline on `echo` or fake providers.
- **Experiments (`agentship_eval.experiment`):** `run_experiment()` comparing prompt, model, parameter, and multi-agent team member overrides against a baseline.
