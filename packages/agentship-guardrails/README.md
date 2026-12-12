# agentship-guardrails

Best-of-breed content checkers behind the AgentShip guardrail registry.

```bash
pip install "agentship-sdk[guardrails]"
```

The kernel ships the guardrail port, the registry, and vendor-free built-ins (pattern
PII, injection heuristics, operator regexes, length). This package ships adapters that
plug into the same registry by entry point — no kernel edits, no new YAML vocabulary:

| name | what it does | what it needs |
| --- | --- | --- |
| `presidio_pii` | NER-grade PII screening (patterns + spaCy), span-level, redactable | a spaCy model (`en_core_web_sm` default) |

Declare one in the spec and every seam runs it:

```yaml
guardrails:
  on_check_error: block        # fail closed unless you say otherwise
  checks:
    - guardrail: presidio_pii
      action: redact           # block | redact | log
      stages: [input, output, tool_result]
      options:
        entities: [EMAIL_ADDRESS, PHONE_NUMBER, CREDIT_CARD, US_SSN]
        score_threshold: 0.5
```

Findings carry category and span — never the matched text — so they ride traces and
error bodies the way every guardrail's findings do. A missing spaCy model fails
`agentship build` with the install command, not the first user's turn.