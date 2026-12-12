# Guardrails

Content checks at the seams of a turn — what the caller sent, what the agent
answered — declared in YAML, run through the middleware pipeline on every engine,
and honest about what each detector is. A PII pattern in a prompt, an injection
phrase aimed at the model, a runaway answer: each one is a line in the spec and a
category on the trace.

## What it is

- **A `guardrails:` spec block.** Checks are declared beside `tools:` and
  `observability:` — which guardrail, at which seam (`input` / `output`), and what
  happens on a hit (`block` / `redact` / `log`). The block is wiring: no secrets, no
  content, safe to commit.
- **A port and a registry.** `agentship.guardrails.Guardrail` is the contract —
  `check(stage, text) -> list[Finding]` — and `GUARDRAILS` is the registry engines,
  models and speech providers already use: a vendor ships a class plus one
  `[project.entry-points]` line under `agentship.guardrails` and it becomes
  nameable from YAML. The kernel imports none of them.
- **Vendor-free built-ins.** Four detectors ship with the core, with no provider,
  no network, no model download: `pii_patterns` (email, US phone/SSN, Luhn-checked
  cards, AWS/OpenAI/GitHub/Slack secrets, PEM keys, JWTs), `injection_heuristics`
  (the phrasings that fill every red-team transcript), `pattern` (your own regexes,
  named for alerting), and `length` (per-side character ceilings). They are the
  baseline, named for exactly what they match — not a complete PII or injection
  solution, and the docs say so.
- **The registry's first real adapter.** `agentship-guardrails` — `pip install
  "agentship-sdk[guardrails]"` — ships `presidio_pii`: Presidio's pattern+NER PII
  analyzer behind the same port, nameable from the same YAML:

  ```yaml
  guardrails:
    checks:
      - guardrail: presidio_pii
        action: redact
        stages: [input, output, tool_result]
        options:
          entities: [EMAIL_ADDRESS, PHONE_NUMBER, CREDIT_CARD, US_SSN]
          score_threshold: 0.5   # precision-first; 0.0 trusts the recognizers wholly
  ```

  Its results become the same `Finding`s — category (`pii.email_address`, named for
  the recognizer that fired) and span, never matched text — running through the same
  action semantics at all three seams. The middleware cannot tell it from a built-in,
  and neither should an operator's alerting. The spaCy model is a deployment decision,
  not a silent default: `en_core_web_sm` (~12 MB) is the default, the 500 MB
  `en_core_web_lg` is named in the spec, and a missing model fails the *build* with the
  exact install command — checked before Presidio's loader sees it, because that loader
  auto-downloads and, on a bad model name, exits the process from inside spaCy's CLI.
  A guardrail must not take the host down over a spec typo.
- **Findings never carry the matched text.** A `Finding` names the category
  (`pii.email`) and the span — never the content. The finding rides on a trace span
  and in an error body; echoing a user's PII or an injection payload back through
  either would make the rail the leak it exists to prevent. The service's 422 body
  and the stream's error frame are asserted on the wire, not just in unit tests.
- **Three seams, one runner.** `input` and `output` are checked by the middleware on
  every engine. `tool_result` — where indirect injection actually arrives — is
  engine work: an engine that declares `tool_result_guardrails` vets every tool
  result in its wrapper (LangGraph does, native and MCP tools alike), and the
  capability gate rejects the check on an engine that does not, so it is never
  silently dropped. The action semantics live in one runner, so `block` cannot mean
  one thing at one seam and another at the next.
- **Fail closed by default.** A `block` check refuses the turn; a guardrail whose
  own check *breaks* fails the turn too, unless the spec explicitly says
  `on_check_error: allow` — the same rule the idempotency ledger applies to a
  missing table. A deployment that cannot say which it wants has not decided.
- **Spans that show their work.** One `guardrail.input` / `guardrail.output` span
  per stage per turn, under the root `agent` span: which checks ran, which
  categories fired, and the decision — `pass`, `redact`, `block`, `log`, or
  `skipped`. "The rail ran and found nothing" is distinguishable from "the rail
  never ran".
- **Decisions ride the stream.** Every check that ran at the input and output seams
  emits a `guard` frame — `{stage, verdict, validator}` — ahead of the answer: a
  client watching the stream (Studio renders them as steps) sees the rail ran and
  what it decided, instead of guessing from a collapsed trace panel. `block` emits
  nothing: it speaks through the error channel, which already names the categories.
  The frames carry no matched text — the no-content rule extends to them, asserted
  on the wire. At the `tool_result` seam the decisions are trace-only for now: that
  check runs inside the engine, where there is no stream to surface them on.

## How to use it

```yaml
# guarded.yaml
name: support
engine: langgraph
model: openai/gpt-4o-mini
prompt: You are a concise support assistant.
tools: [web_search]

guardrails:
  checks:
    - pii_patterns                      # every seam, block on a hit
    - guardrail: injection_heuristics   # input + tool_result — the seams injection is read from
      stages: [input, tool_result]
    - guardrail: pattern                # your own rules, named for alerting
      action: redact
      options:
        patterns:
          - name: internal-codes
            regex: "INT-[0-9]{4,}"
```

Three actions, one meaning each:

| action | on a hit |
|---|---|
| `block` (default) | the turn is refused — 422 `guardrail_violation` over REST, an error frame on a stream, nothing of the answer delivered. At the `tool_result` seam the *tool's output* is withheld and the model is told why — the turn survives, the poisoned text never enters the context |
| `redact` | the spans are rewritten out (`[redacted:pii.email]`) and the turn proceeds |
| `log` | the finding lands on the trace and the turn passes — audit-mode rollout |

**History matches what the client got.** The engine stores the raw answer before the
output check runs. So when an output check blocks or redacts, the stored answer is
rewritten too: to the redacted text, or to `[answer withheld by guardrail: <categories>]`.
Otherwise the model would read the withheld answer next turn and could be asked to
repeat it. This uses the engine's `amend_conversation`; an engine that keeps no history
has nothing to correct.

A bare name (`- injection_heuristics`) runs at the default `input`/`output` stages,
narrowed to the ones that guardrail supports. Writing `stages:` out by hand is checked
strictly: naming a stage the guardrail cannot run fails the build.

An agent with no `guardrails:` block pays nothing: no middleware, no buffering, no
latency. The plumbing exists exactly where it is declared.

## What it is not yet

Honest status, in the house style:

- **`tool_result` is enforced on LangGraph, not everywhere.** The LangGraph engine
  declares `tool_result_guardrails` and vets every tool result — native and MCP —
  in its wrapper; a conformance cell pins the wiring, and the capability gate
  refuses the check on an engine that does not declare it (so a future engine that
  has not wired it cannot silently drop the checks). Echo declares nothing and never
  will — it is the vendor-free skeleton. The ADK bridge (#98) will wire the seam
  there the way it wires stop-at-step-boundary.
- **The built-ins are a baseline, not a ceiling.** An email regex does not know a
  phone number from a date; a heuristic does not catch a novel framing. The upgrade
  path is the registry, and the first step on it has shipped: `presidio_pii` in
  `agentship-guardrails` (NER-grade PII, above). A NeMo rails runtime or a
  model-based classifier would register under the same name and be nameable from the
  same YAML. Which layer an agent runs is a status-table fact, stated where readers
  look.
- **No per-tenant rail selection yet.** The block is per-agent. Serving different
  rails to different tenants is a gateway concern (#110/#111 territory) and stays
  out of the kernel for now.

## How it is proven

- The built-ins' own suites: every entity in the pack fires and clean prose does
  not; a digit run that fails Luhn is not a card; every way to misdeclare a pattern
  guard fails at build.
- The middleware's: `block` refuses with categories and never the text, `redact`
  rewrites and proceeds, `log` passes, a broken guardrail fails closed by default
  and open only when the spec says so, and an unknown guardrail name fails the
  build — which is where `agentship verify` and `serve` catch it before a port binds.
- The streaming contract: a guarded stream is held until the aggregate is checked —
  a clean turn keeps its token-by-token granularity, a redacted turn emits the
  checked text, a blocked turn emits nothing of the answer. Asserted on echo, on
  the real LangGraph engine, and on the wire (SSE frames).
- The tool-result seam: a blocked result never reaches the model (it reads a
  message naming the categories, not the content), a redacted one carries the
  masks, native and MCP tools are vetted alike — including the content-block list a
  real MCP result arrives as (text blocks are checked; image and file blocks are not
  content-checked), and a side-effecting tool's result
  is vetted after the ledger — including on replay. The conformance matrix carries
  the cell: echo rejects the check, LangGraph's compiled artifact exposes the
  active guard.
- The trace rule: the recorded span attributes are asserted to contain the decision
  and the categories — and never the matched content.
- The adapter's, in two tiers. A stubbed analyzer proves the mapping, the option
  pass-through, the validation, and the build-time model check offline — including
  that a missing model fails with the install command rather than exiting the process
  (Presidio's loader auto-downloads, and spaCy's CLI exits on a bad name; the adapter
  checks the model's presence first, so that path is never reached from a library
  call). A model-gated suite — skipped where the spaCy model is absent, because
  models are not on PyPI — proves the recognizers actually fire, that redaction
  rewrites real spans, that entity narrowing excludes what it should, and that the
  default score threshold drops the recognizers' noise floor.