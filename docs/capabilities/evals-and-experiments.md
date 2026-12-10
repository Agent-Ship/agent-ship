# Evals & Experiments

Run any AgentShip YAML spec (single agent or multi-agent team) against a versioned
dataset offline or in CI, score outputs with plugin scorers, and compare prompt, model,
parameter, or team-member variants against a baseline — with zero cloud lock-in.

Install the eval package via the SDK extra:

```bash
pip install "agentship-sdk[eval]"
```

## What it is

- **Dedicated `agentship-eval` package (`import agentship_eval`).** Keeps
  `agentship-core` lightweight while sharing the same lockstep version across the
  workspace. `agentship eval` lazily imports `agentship_eval` and prints the install
  hint if it is absent.
- **Immutable, content-addressed datasets (`agentship_eval.dataset`).** Load `.jsonl`
  or `.yaml` files into a frozen `EvalDataset`. Every dataset receives a deterministic
  16-hex SHA-256 `version` computed from its canonicalized cases.
- **Plugin scorers via `agentship.scorers` (`agentship_eval.scorers`).** Sync or async
  scorers implement `Scorer` (`score(case, output, *, trace) -> ScoreResult`) and
  register under `[project.entry-points."agentship.scorers"]` — the same pattern as
  `agentship.engines` and `agentship.observers` — so external scorers (e.g. Kitaru,
  RAGAS) plug in with no core or eval edits. Five built-ins ship out of the box:
  - `contains` (default): case-insensitive substring match against `expected`.
  - `exact`: stripped exact match against `expected`.
  - `regex`: regular-expression match against `pattern` (or `expected`).
  - `json_fields`: parses raw or markdown-fenced JSON objects and verifies every
    key/value in `expected_json`.
  - `llm_judge`: accepts a sync/async `judge_fn` or a judge `AgentSpec` run through
    `build_agent`, failing closed on unparseable output.
- **Offline runner (`agentship_eval.runner`).** `run_eval()` executes cases through
  `build_agent(spec, observer=RecordingObserver())` (or a custom `Runner`), recording
  per-case latency, `agentship.cost.usd`, and `TraceView`. Works completely offline
  with `engine: echo` or fake providers.
- **`agentship eval` CLI (`agentship-cli`).** Prints a pass/cost/latency table or JSON
  report, optionally writes `--output report.json`, and gates CI with
  `--min-pass-rate`.
- **Baseline-vs-variant experiments (`agentship_eval.experiment`).** Declare `prompt`,
  `model`, `params` (`ModelParams`), or multi-agent `members` overrides in YAML and run
  `agentship eval --variants variants.yaml` to get pass-rate, cost, and latency deltas
  plus exact `improved_cases` and `regressed_cases`.

## How to use it

### 1. Write a dataset (`.jsonl` or `.yaml`)

```json
{"id": "c1", "input": "hello", "expected": "hello", "pattern": "^echo:"}
{"id": "c2", "input": "world", "expected": "world", "pattern": "^echo:"}
```

### 2. Run `agentship eval`

```bash
agentship eval examples/hello.yaml \
  --dataset cases.jsonl \
  --scorer contains --scorer regex \
  --min-pass-rate 0.8 \
  --output eval-report.json
```

### 3. Compare variants against a baseline

```yaml
# variants.yaml
variants:
  - name: concise-prompt
    prompt: "Answer in one sentence."
    params:
      temperature: 0.1
  - name: billing-gpt4o
    members:
      billing:
        model: openai/gpt-4o
```

```bash
agentship eval team.yaml \
  --dataset cases.jsonl \
  --variants variants.yaml \
  --format table
```

### 4. Register a custom scorer plugin

```toml
# In your package's pyproject.toml
[project.entry-points."agentship.scorers"]
my_scorer = "my_pkg.scorers:MyScorer"
```

### 5. Use from Python (e.g. `agentship-learning` promotion gates)

```python
from agentship.spec import AgentSpec
from agentship_eval import EvalCase, EvalDataset, resolve_scorer, run_eval

spec = AgentSpec(name="hello", engine="echo")
dataset = EvalDataset.from_cases([EvalCase(id="c1", input="hi", expected="hi")])
report = await run_eval(spec, dataset, scorers=[resolve_scorer("contains")])
assert report.passed_threshold(1.0)
```

## Status & limits

- **Shipped:** `agentship-eval` package (`agentship-sdk[eval]`), content-addressed
  datasets, `agentship.scorers` entry-point registry + 5 built-in scorers, `agentship
  eval` CLI with `--min-pass-rate`, and single-agent / multi-agent `--variants`
  experiments.
- **Out of scope:** parallel distributed fan-out (planned via Argo Workflows) and
  Kitaru trace replay (tracked separately in `#88`).
