### Added
- **Agents can evolve from their own traces, behind an eval gate and a named human approval
  (`agentship-learning`, `agentship learn`).** A new package, installed with
  `agentship-sdk[learning]`, so the kernel stays small. `read_otlp_json` reads an OTel
  Collector `file` export back into `TraceView` trees. `examples_from_traces` joins feedback
  by trace id into a `Dataset` whose version is its digest. `apply_overlay` limits a candidate
  to `prompt`/`model`/`params`/`skills`. `agentship_eval.run_eval` replays the dataset (via
  `Dataset.to_eval_dataset`) for the active revision and the candidate, and `compare` applies a `GatePolicy` (no regressions, no
  pass-rate drop, optional cost ratio). `Evolution` refuses approval without a passing gate
  run against the active revision, and refuses promotion without an approval after it;
  `rollback` restores the previous revision. Revisions and the ledger live in a
  `LearningStore` chosen through the `agentship.learning_stores` entry-point group (plain
  files by default). `agentship learn dataset | propose | evaluate | approve | promote |
  rollback | history` drives the loop; `evaluate` takes `--scorer` names from
  `agentship.scorers` and exits non-zero when the gate fails.
