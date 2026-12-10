### Added
- **Continual learning is documented (ADR 0007, capability page).** The ADR records the
  Kitaru vs RELAI agent-eval-loop comparison and why AgentShip builds only the gate, approval
  and promotion while Kitaru handles trace analysis and recorded-tool replay; the capability
  page shows the loop end to end and its limits.

- **`agentship learn` drives the continual-learning loop from the command line.**
  `dataset | propose | evaluate | approve | promote | rollback | history`; `evaluate` exits
  non-zero when the gate fails so a CI job can stop there.

- **Promotion needs a passing gate run *and* a named human approval (`EvolutionStore`).**
  Revisions and an append-only ledger live in plain files. `approve` is refused without a
  passing gate run against the currently active revision; `promote` is refused without an
  approval after that run, can rewrite the agent's spec YAML, and voids older gate runs;
  `rollback` restores the previous revision.

- **A candidate is measured against the baseline before anyone is asked to promote it.**
  `evaluate` replays a dataset through the real runtime (cost read from the same span
  attributes production carries; a crash counts as a failure), and `compare` applies a
  `GatePolicy` to the paired results: by default no regressions and no drop in pass rate, with
  an optional cost ratio.

- **Recorded turns become a versioned dataset; candidates are bounded spec overlays.**
  `examples_from_traces` keeps turns recorded with `capture_content: true`, joins feedback by
  trace id (`rating: up` keeps the recorded answer as a regression check, `expected` is a
  correction), and a `Dataset` version is a digest of its examples. `apply_overlay` builds a
  candidate that may change only `prompt`/`model`/`params`/`skills`, identified by
  `revision_id`, so a learning loop can never change an agent's engine, tools or exposure.

- **Agent traces could be exported but never read back (`agentship.learning.read_otlp_json`).**
  The first piece of continual learning (ADR 0007): `read_otlp_json` reads OTLP/JSON, the
  format an OTel Collector `file` exporter writes (one document or JSON lines, hex or base64
  ids), and rebuilds AgentShip's own `TraceView` trees, so downstream code works the same
  whichever backend the agent also exports to.
