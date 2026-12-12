# 0012 — Guardrails behind a port, a registry, and an honest stage vocabulary

**Status:** accepted · **Scope:** `agentship.guardrails`, the `guardrails:` spec block, the streaming hold

## Context

The README has always listed guardrails/PII among what is *not* built, and the spec
carried a NOTE saying the `guardrails:` block would land with its own phase — the
seams were pre-cut for it (the `safety_gate` node in the supervisor template, the
`guardrail.input` / `guardrail.output` span names in `semconv`, the `guard` event
type in the service's stream vocabulary, the middleware docstring naming guardrails
as a concrete middleware). What was missing was the pillar itself.

The 2026 landscape forced three constraints:

- **The libraries churn.** LLM Guard was archived in July 2026; Guardrails AI's hub
  and hosted inference shut down in August and the company was acquired in September;
  NeMo's Kubernetes microservice was sunset in October (the library lives). Whatever
  we integrate becomes a registry entry, not a dependency — the same shape as
  engines, models, speech providers and exporters.
- **Agents need tool-result checking, and that is engine work.** Indirect injection
  arrives in what tools bring back. The middleware seam sees the turn's input and
  its final answer; it cannot see a tool result. Claiming a stage nobody enforces is
  the over-claim the conformance grid exists to catch.
- **A rail that leaks what it caught is worse than none.** Findings ride on traces
  and in error bodies. The PHI gate already rules that user ids reach a trace only
  as a salted hash; the same rule applies to matched content.

## Decision

**A port, a registry, and four vendor-free built-ins.** `agentship.guardrails`
ships `Guardrail` (the `check(stage, text) -> list[Finding]` contract), `GUARDRAILS`
(the entry-point registry, same mechanism as every other adapter concern), and four
built-ins — `pii_patterns`, `injection_heuristics`, `pattern`, `length` — that need
no provider, no network and no model download. The built-ins are the *baseline*,
named for exactly what they match (US-shaped patterns say so; the credit-card
pattern proposes, Luhn disposes). Presidio, NeMo and model-based classifiers are
registry entries for later, not kernel dependencies.

**Three actions, fail closed by default.** `block` refuses the turn; `redact`
rewrites the spans out and proceeds; `log` records and passes. A guardrail whose own
check *raises* fails the turn unless the spec explicitly sets
`on_check_error: allow` — the ledger's rule (a missing table fails the call closed)
applied to rails.

**Findings carry categories and spans, never content.** `Finding` has no field for
the matched text, by construction. The service's 422 body and the stream's error
frame are asserted on the wire to contain no matched content.

**The stage vocabulary is what is enforced.** `input` and `output` — checked by the
middleware on every engine, including the buffered-stream contract that makes output
checks real on `:stream` (the turn's events are held until the aggregate is checked;
a clean turn keeps its granularity, a blocked turn emits nothing of the answer).
`tool_result` joins the `GuardrailStage` Literal when — and only when — an engine
enforces it and conformance proves it. Declaring it earlier would be a spec field
the capability gate could not honour.

## Consequence

**Buys:** the README's admitted gap closes with the house's honesty rules intact;
the third pillar (after memory and auth) lands on seams that were cut for it; an
operator can roll a rail out in audit mode (`log`), then redact, then block, without
a code change; a vendor adapter is one entry-point line away.

**Costs:** an agent that declares an output-stage check streams with a hold — the
complete answer is vetted before delivery, so time-to-first-frame becomes
time-to-complete-answer. That is the price of the claim, stated in the capability
page rather than discovered in production. Input-only and `log`-only declarations
keep streaming token-by-token.

**Must not break:** the no-content rule on findings, spans, error bodies and stream
frames; the fail-closed default for broken checks; the build-time resolution of
guardrail names and options (so `verify` and `serve` catch misdeclaration before a
port binds); and the stage vocabulary's honesty — a stage enters it only with an
enforcing engine and a proving cell behind it.
## Update — the vocabulary grew, with an enforcer behind it (same slice series)

The Decision deferred `tool_result` until "an engine enforces it and conformance
proves it". That trigger fired: the LangGraph engine now declares
`tool_result_guardrails` and vets every tool result — native and MCP alike — in its
wrapper, through the same runner and the same three actions as the other seams. A
blocked *tool result* degrades to a model-readable refusal (the house rule for tool
failures: one bad tool should not crash the turn), so the poisoned text never
enters the model's context or the checkpoints that follow it. The capability gate
rejects a `tool_result` check on an engine that does not declare the seam, and the
conformance matrix carries the cell: a non-declaring engine refuses the request, a
declaring engine's compiled artifact exposes the active guard.

What did not change: the no-content rule, the fail-closed default, build-time
resolution, and the rule that a stage enters the vocabulary only with an enforcer
and a proving cell behind it.

## Update — the registry got its first real consumer (the adapter package)

The Decision's bet was that a vendor adapter would be "one entry-point line away".
That bet was cashed with a real vendor: `agentship-guardrails` is a new lockstep
sibling package putting Presidio — the PII analyzer the PII-detection ecosystem
itself uses — behind the same port. `presidio_pii` is declared in the same YAML,
produces the same `Finding`s (category and span, never matched text), and runs
through the same runner at all three seams. The middleware cannot tell it from a
built-in, and neither should an operator's alerting.

Two decisions the adapter forced into the open, both resolved in the house style:

* **The model is a deployment decision, not a silent default.** Presidio's loader
  auto-downloads a missing spaCy model — and on a bad model name, exits the process
  from inside spaCy's CLI. The adapter checks the model's presence *before*
  Presidio sees it, so a spec typo fails the build with the exact install command
  instead of silently pulling half a gigabyte or taking the host down. The default
  is the ~12 MB `en_core_web_sm`; the 500 MB `en_core_web_lg` is named in the spec.
* **Adapters ship in a sibling package, not the kernel.** The core stays vendor-free
  (its test suite proves it), and the adapter package joins the lockstep sibling
  set — same version, same release, same CI. `agentship-sdk[guardrails]` pulls it
  in; `[starter]` does not: a new user's first agent should not pay for a spaCy
  model.

What did not change: the no-content rule, the fail-closed default, build-time
resolution — now including the model's presence — and the rule that the registry
holds the class while the middleware instantiates it once per declared check.

## Update — the decisions ride the stream (same slice series)

The `guard` event type was declared in the v1 stream vocabulary from the start, and
Studio carried a renderer for it — but nothing emitted it: a declared-but-dead seam,
the exact shape of lie this project does not tell. It now does. One frame per check
that ran at the input and output seams — `{stage, verdict, validator}`, verdict in
`pass` / `log` / `redact` / `check_error` — emitted ahead of the answer, drained from
a turn-scoped list the middleware appends and the runtime clears (the same shape as
the idempotency handle on the run context: turn-scoped observation, never identity).

Three decisions inside that:

* **`block` emits nothing.** It raises, and the error channel (422 / error frame)
  already carries the categories — a guard frame would be a second, weaker signal of
  the same failure.
* **The no-content rule extends to the frames.** They name the validator and the
  verdict, never the matched text — asserted on the wire, next to the error-body
  assertions.
* **The `tool_result` seam is trace-only, for now.** Its check runs inside the
  engine, where there is no stream to surface frames on; surfacing them is engine
  work, and it lands with the engine that proves it — the same rule the stage
  vocabulary follows.
