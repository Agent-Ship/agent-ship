# Continual learning

An agent can improve from its own production traffic without anyone hand-editing a spec in
production. Traces become a dataset, a candidate change is measured against the agent that is
serving today, and only a candidate that passes the gate *and* has a named human's approval is
promoted. Every step is in a ledger, and rollback is one command.

It ships as its own package so the kernel stays small:

```bash
pip install "agentship-sdk[learning]"
```

Without it, `agentship learn` says which package to install.

## What it is

- **Traces in the standard wire format.** `read_otlp_json` reads OTLP/JSON, what the OTel
  Collector's `file` exporter writes, and rebuilds AgentShip's `TraceView`. It does not matter
  whether the agent also exports to Phoenix, Langfuse or Opik.
- **A dataset you can name.** `examples_from_traces` keeps turns recorded with
  `capture_content: true`, joins feedback by trace id, and a `Dataset` version is a hash of its
  examples.
- **Bounded candidates.** A candidate may change `prompt`, `model`, `params` or `skills` and
  nothing else, so a learning loop cannot change an agent's engine, tools or exposure.
- **A paired gate.** The dataset is replayed with `agentship_eval.run_eval` (see
  [Evals and experiments](evals-and-experiments.md)) for the active revision and the candidate,
  scored by any `agentship.scorers` scorer (`--scorer`, default `contains`). `GatePolicy` defaults: at least one scored example, no regressions, no drop in
  pass rate; a cost ratio can be added.
- **Human approval, then promotion.** `approve` needs a passing gate run against the revision
  that is active now; `promote` needs an approval after that run. Promoting another revision
  voids older gate runs.
- **A pluggable store.** Revisions and the ledger go through a `LearningStore`. A plain path
  uses the file store; `<scheme>://...` picks a store a package registers under the
  `agentship.learning_stores` entry-point group.

## Use it

Export traces with a Collector `file` exporter and record content for the agent:

```yaml
observability:
  exporter: phoenix
  capture_content: true
```

Feedback is JSON lines keyed by trace id:

```json
{"trace_id": "0af7651916cd43dd8448eb211c80319c", "rating": "up"}
{"trace_id": "1bf7651916cd43dd8448eb211c80319d", "expected": "Refunds take 30 days."}
```

Then:

```bash
agentship learn dataset traces.jsonl --feedback feedback.jsonl --agent support --out support.jsonl
agentship learn propose agents/support.yaml --prompt-file prompts/v2.txt --rationale "cite policy"
agentship learn evaluate support <revision> --dataset support.jsonl --policy gate.yaml
agentship learn approve support <revision> --by harshul
agentship learn promote support <revision> --by ci --write-to agents/support.yaml
agentship learn history support
agentship learn rollback support --by harshul --write-to agents/support.yaml
```

`evaluate` exits non-zero when the gate fails, so a CI job can stop there. The store defaults to
`.agentship/evolution/`; keep it in the agent's repository so a promotion is a reviewable diff.

From Python, the same pieces are in `agentship_learning` (`Evolution(open_store(path))` for the
promotion rules).

## Limits

- Examples carry only an `expected` answer, so scorers that need `pattern` or `expected_json`
  abstain. Datasets need corrections or thumbs-up turns before anything is scored.
- Replay calls live models and tools. Recorded-tool replay comes through Kitaru (follow-up).
- Candidates are proposed by a person or an external optimiser; AgentShip does not generate them
  yet. Fine-tuning is not included.
- The file store assumes one writer per agent.

## Proven by

- `packages/agentship-learning/tests/test_learning.py`: OTLP reading, feedback joins, dataset
  versioning, the overlay guard, the gate's regression and cost rules, store resolution, and
  the gate → approval → promotion → rollback ordering.
- `packages/agentship-learning/tests/test_otlp_reader_parity.py`: spans from the real OTel
  observer, encoded as OTLP, read back into the same tree `RecordingObserver` captured.
- `packages/agentship-cli/tests/test_cli_learn.py`: the whole loop through `agentship learn`,
  and the install hint when the package is missing.
