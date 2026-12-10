# 0013 — Generative UI via A2UI 1.0 and MCP Apps

- **Status:** Accepted
- **Date:** 2026-12-09
- **Milestone:** `0.2.0`

## Context

AgentShip agents could previously answer only in text. Downstream consumers (such as HealthLogue)
had to prompt models to embed bespoke UI-block JSON inside prose replies, which breaks text-only
channels, leaks broken JSON while streaming, and couples agent prompts to one frontend's custom
schema.

Two open standards now cover the two halves of agent-driven UI:

1. **A2UI 1.0** (`application/a2ui+json`, A2A extension `https://a2ui.org/a2a-extension/a2ui/v1.0`)
   for declarative, agent-authored surfaces rendered natively by the host.
2. **MCP Apps (SEP-1865)** (`io.modelcontextprotocol/ui`, `ui://` resources with MIME
   `text/html;profile=mcp-app`) for tool-owned interactive HTML views rendered in sandboxed iframes.

## Decision

1. **Out-of-band per-turn channels, never JSON in prose.** Add `RunContext.a2ui_messages` and
   `RunContext.mcp_apps`, surfaced on `Result.a2ui` / `Result.mcp_apps`, `InvokeResponse`,
   typed SSE/WS frames (`a2ui`, `mcp_app`), and A2A `DataPart` items with
   `metadata.mimeType = "application/a2ui+json"`.
2. **Opt-in A2UI via `AgentSpec.a2ui: bool = False`.** Agents opting in receive the built-in
   `emit_a2ui` tool and prompt guidance; existing agents remain byte-for-byte unchanged.
3. **Strict boundary validation.** `A2UIMessage` validates `version == "1.0"` and exactly one
   envelope (`createSurface`, `updateComponents`, `updateDataModel`, `deleteSurface`); invalid
   tool calls return a validation message to the model instead of crashing the turn.
   `MCPAppResource` enforces `ui://` and `text/html;profile=mcp-app`.
4. **Zero-CDN Studio rendering.** Studio renders the A2UI 1.0 Basic Catalog inline with HTML
   escaping and renders MCP Apps inside `sandbox="allow-scripts"` iframes (without
   `allow-same-origin`) with an injected `Content-Security-Policy`.

## Consequences

- Host apps (including HealthLogue) can migrate off prose-embedded UI JSON onto standard A2UI 1.0
  envelopes while text-only channels stay clean.
- A2A clients discover A2UI capability via `capabilities.extensions` on the Agent Card and receive
  standard `DataPart` payloads validated against `a2a-sdk`.
- Full bidirectional `postMessage` JSON-RPC callbacks from MCP App iframes back to MCP tools are
  deferred to a follow-up PR so the initial sandbox stays minimal and safe.
