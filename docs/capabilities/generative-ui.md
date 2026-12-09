# Generative UI (A2UI 1.0 & MCP Apps)

Agents often need to return interactive forms, cards, checklists, or data visualizations alongside
their prose reply — without embedding raw JSON inside the text stream. AgentShip supports two
complementary open standards out-of-band:

- **[A2UI 1.0](https://a2ui.org/)** — declarative, agent-authored UI surfaces (`createSurface`,
  `updateComponents`, `updateDataModel`, `deleteSurface`) rendered natively by the host app or
  AgentShip Studio.
- **[MCP Apps (SEP-1865)](https://modelcontextprotocol.io/extensions/apps/overview)** — tool-owned
  `ui://` HTML views (`text/html;profile=mcp-app`) from MCP servers, rendered inside sandboxed
  iframes.

Text-only channels always receive clean prose with zero UI JSON embedded.

## Enabling A2UI 1.0 on an agent

Opt in with `a2ui: true` in the agent spec:

```yaml
name: intake-ui
model: openai/gpt-4o-mini
a2ui: true
prompt: |
  Help the user fill out intake forms. Use emit_a2ui for structured forms and
  keep your prose reply concise and free of JSON.
```

When `a2ui: true` is set:

1. `agentship-langgraph` appends A2UI 1.0 guidance to the system prompt and binds the built-in
   `emit_a2ui` tool.
2. Each call to `emit_a2ui` validates the envelope against `agentship.a2ui.A2UIMessage`
   (`version == "1.0"`, exactly one envelope key) and appends it to `RunContext.a2ui_messages`.
   Invalid envelopes return an actionable validation error string to the model so it can self-correct.
3. `RunnableAgent.run()` attaches the channel to `Result.a2ui`; `stream()` yields typed
   `Event(type="a2ui", data=...)` frames.

## Wire formats

| Transport | A2UI 1.0 | MCP Apps (`ui://`) |
|---|---|---|
| REST `POST /v1/agents/{name}:invoke` | `InvokeResponse.a2ui` (`list[dict]`) | `InvokeResponse.mcp_apps` (`list[dict]`) |
| SSE `POST /v1/agents/{name}:stream` | `event: a2ui` frame | `event: mcp_app` frame |
| WebSocket `WS /v1/agents/{name}/live` | `{"type": "a2ui", "data": ...}` | `{"type": "mcp_app", "data": ...}` |
| A2A `POST /a2a/{name}` | `DataPart` with `metadata.mimeType = "application/a2ui+json"` | N/A |
| A2A Agent Card | `capabilities.extensions` includes `https://a2ui.org/a2a-extension/a2ui/v1.0` | N/A |

## MCP Apps (`ui://` resources)

When an MCP server declares a tool with `_meta.ui.resourceUri` pointing to a `ui://` resource:

1. `agentship_langgraph.mcp.wrap_mcp_app_tool()` detects `_meta.ui.resourceUri` at discovery time.
2. After the tool executes, AgentShip fetches the `ui://` resource via `MultiServerMCPClient`,
   validates the `ui://` scheme and `text/html;profile=mcp-app` MIME type (`MCPAppResource`), and
   emits it out-of-band via `emit_mcp_app()`.
3. Fetch failures degrade gracefully with a warning log and never break the underlying tool call.

## Rendering in AgentShip Studio

AgentShip Studio (`/studio`) renders both protocols inline beneath the agent's prose reply with no
external CDN or build step:

- **A2UI 1.0**: Basic Catalog (`Text`, `Column`, `Row`, `Card`, `List`, `Divider`, `Image`,
  `Button`, `TextField`, `CheckBox`) with progressive surface updates, RFC 6901 JSON Pointer data
  binding, live input state, `Button` action dispatch, and strict HTML escaping.
- **MCP Apps**: `<iframe sandbox="allow-scripts" referrerpolicy="no-referrer" srcdoc="...">`
  (without `allow-same-origin`) with an injected `Content-Security-Policy` honoring `_meta.ui.csp`.

See [ADR 0013](../decisions/0013-generative-ui-a2ui-and-mcp-apps.md) for the architectural
rationale.
