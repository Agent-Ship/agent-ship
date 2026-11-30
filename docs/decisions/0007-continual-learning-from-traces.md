# 0007 — Continual learning from traces: build a thin gated loop, integrate Kitaru for analysis and replay

**Status:** proposed · **Scope:** `agentship.learning` (core), `agentship learn` (CLI); the
Kitaru bridge, optimiser adapters and fine-tuning are follow-ups

## Context

Every AgentShip turn already produces one OpenTelemetry span tree (root `agent <name>` span with
`thread_id`, model spans with tokens and cost, tool spans) and ships it over OTLP to Phoenix,
Langfuse or Opik. The owner asked for a *continual-learning module* on top: production traces
become datasets and feedback, candidate improvements are generated (prompt or spec revisions,
model choice, optionally a fine-tune), candidates are validated against evals before promotion,
and every version is recorded so an agent evolves over time behind a human approval gate. He
named two candidates, "zenml kitaru" and "relai".

Both were researched against the five things such a loop needs (November 2026, from
[kitaru.ai](https://kitaru.ai), [docs.zenml.io/kitaru](https://docs.zenml.io/kitaru),
[relai.ai](https://relai.ai) and
[github.com/relai-ai/agent-eval-loop](https://github.com/relai-ai/agent-eval-loop)). "Relai" is
RELAI's **agent-eval-loop**, an open-source plugin for coding agents (Claude Code, Codex); there
is no other product of that name in this space.

| Capability | ZenML Labs Kitaru | RELAI agent-eval-loop | AgentShip today |
|---|---|---|---|
| **What it is** | Self-hostable server (FastAPI + Postgres) plus workers; Apache-2.0 | A skill set your coding agent runs in your repo; versioned files and Harbor tasks, no server; Apache-2.0 | One OTel span tree per turn; `TraceView` / `RecordingObserver` read port |
| **Learning from traces** | Core feature: imports from Phoenix, Langfuse, LangSmith, Braintrust, Logfire, MLflow or Kitaru JSONL into sessions; analyzers and investigations find failure patterns | A `trace-review` skill reads traces you hand it and turns findings into eval tasks | Traces exported, but nothing reads them back |
| **Prompt optimisation** | No optimiser; an *experiment* applies a prompt, model or parameter override you supply | The `improve` skill has the coding agent edit prompts, tools, workflows, memory or model settings, keeping a change only when the frozen evals improve | None |
| **Eval-driven improvement** | Evaluators (code, LLM-judge) run over sessions and cohorts; experiments compare a change against a cohort | Core feature: build and freeze an eval suite, record a baseline, compare every change to it | `agentship verify` proves capabilities, not agent quality |
| **Fine-tuning on traces** | Not offered | Not offered | None |
| **Simulation / replay** | Replays a cohort with a change; tool results can come from the recording so replay never touches real systems; immutable cohort versions | Harbor tasks run the agent in containers against the frozen suite | Request hash on every model span; content only with `capture_content` |
| **Runs in production, self-hosted** | Yes: Helm chart for the server, your Postgres, workers in your cluster | No: a development-time loop on a developer's machine or CI | Yes |
| **Promotion, versioning, approval** | Experiments record results; no promotion gate into a deployed agent | Records and changes are kept in git; no deployment step | None |

Three things follow. Kitaru is the right tool for the *analysis and replay* half of the loop, and
its Phoenix importer plus Helm chart fit the self-hosted direction. RELAI is a good
*development-time* method for writing an eval suite and improving an agent from a laptop, but it
is not a service a production loop can call. Neither one closes the loop into a deployed agent:
neither has a notion of "the spec currently serving traffic", a promotion gate, an approval or a
rollback. Neither fine-tunes.

## Decision

**Build a thin, vendor-free loop in AgentShip that owns only what nobody else offers (the
dataset contract, the bounded candidate, the paired gate, the human approval, the versioned
promotion), and integrate Kitaru and optimisers behind its seams instead of rebuilding them.**
This is ADR 0001 applied: the part we build is the glue that is specific to AgentShip's spec and
deployment model.

The loop, as shipped in this slice:

1. **Traces → dataset.** `read_otlp_json` reads the standard OTLP/JSON encoding an OTel Collector
   `file` exporter writes, so the same export works whichever UI backend is also attached, and
   rebuilds AgentShip's own `TraceView`. `examples_from_traces` keeps turns that carry their input
   (only those recorded with `capture_content: true`), joins feedback by trace id (`rating: up`
   turns the recorded answer into a regression check, `expected` is a correction), and a
   `Dataset` is content-addressed so a decision names the exact data it was made on.
2. **Candidate.** `apply_overlay` changes only `prompt`, `model`, `params` and `skills`. Engine,
   tools, durability and exposure are the agent's contract, so a learning loop can never widen an
   agent's permissions. A revision id is the hash of the canonical spec.
3. **Gate.** `evaluate` replays the dataset through the real runtime (`build_agent` +
   `RecordingObserver`, so cost comes from the same span attributes production carries) for the
   active revision and the candidate; `compare` is a paired comparison with a `GatePolicy`
   (minimum scored examples, zero regressions by default, minimum pass-rate delta, optional cost
   ratio).
4. **Approval and promotion.** `EvolutionStore` keeps revisions and an append-only ledger.
   `approve` refuses without a passing gate run against the *currently active* revision and
   requires a named person; `promote` refuses without an approval after that gate run, then can
   overwrite the agent's spec YAML. A promotion invalidates every older gate run. `rollback`
   re-activates the previous revision.

`agentship learn dataset | propose | evaluate | approve | promote | rollback | history` drives it.

### What we integrate versus build

| Concern | Integrate | Build (this ADR) |
|---|---|---|
| Trace transport and storage | OTel SDK, OTel Collector, Phoenix / Langfuse / Opik | Nothing new |
| Trace analysis, cohorts, failure clustering | **Kitaru** (imports from the same Phoenix/Langfuse) | Nothing |
| Replay with recorded tool results | **Kitaru** replay | Follow-up: a bridge that runs Kitaru experiments as candidates |
| Writing the eval suite during development | **RELAI** agent-eval-loop (optional, per developer) | Nothing |
| Candidate generation | Optimisers (DSPy / GEPA, a coding agent via RELAI), a human | The bounded overlay they must produce |
| Fine-tuning | A trainer of the team's choice (follow-up) | The dataset export a trainer reads |
| Dataset contract, gate, approval, versioning, promotion | — | `agentship.learning` |

### Mapping onto the self-hosted stack

- **Collection:** the agent's OTLP exporter points at an OTel Collector that fans out to Phoenix
  (UI) and a `file` exporter on a PVC (or object storage). No new protocol.
- **Analysis:** Kitaru's Helm chart in the cluster, Postgres from CloudNativePG, workers as a
  Deployment; it imports from Phoenix.
- **Loop runs:** `agentship learn dataset` and `evaluate` run as a Kubernetes CronJob or an Argo
  Workflow step, against the same model gateway the service uses. Replays that execute tools run
  in the gVisor sandbox class.
- **Promotion:** the store lives in the agent's git repository; `promote --write-to` changes the
  spec file, a PR carries the ledger diff, and Argo CD or Flux deploys it. Kyverno can require
  that a spec change in the deploy repo carries an `approved` ledger entry.

## Consequence

- The loop works today with nothing new deployed: any team that already exports traces can build
  a dataset, gate a prompt or model change and promote it with an auditable approval.
- Kitaru is not a dependency. The seams it plugs into (a dataset, a candidate spec, an
  `EvalReport`) are plain files and dataclasses, so a Kitaru bridge is additive.
- Scoring is deliberately simple (expected-substring). LLM-judge and Kitaru evaluators plug in as
  `Scorer`s; until then, datasets need `expected` answers or thumbs-up turns to be scored.
- Replays call live tools and models. Recorded-tool replay is the reason to adopt Kitaru, and it
  is the first follow-up.
- Datasets carry user input, so they inherit the `capture_content` PHI decision: the reader never
  sees content that was not captured, and dataset files must be stored like traces.
- The file store suits one maintainer per agent; concurrent writers need the Postgres-backed
  store that is a follow-up.
- No fine-tuning yet. A fine-tuned model enters the loop as a `model` overlay and passes the same
  gate, so adding a trainer does not change the promotion path.
