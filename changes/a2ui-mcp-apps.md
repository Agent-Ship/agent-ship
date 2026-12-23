### Added
- **Generative UI documentation and examples.** Added `docs/capabilities/generative-ui.md`
  (with Studio screenshots), `examples/generative-ui.yaml` (A2UI 1.0), and
  `examples/generative-ui-mcp.yaml` + `examples/mcp/vitals_server.py` (a runnable stdio MCP
  server shipping a `ui://` MCP App view).
- **MCP Apps (`ui://`) resource passthrough and Studio sandboxed iframe.** Tools advertising
  `_meta.ui.resourceUri` (`text/html;profile=mcp-app`) now have their `ui://` HTML resources
  fetched out-of-band, carried on `Result.mcp_apps` / `InvokeResponse.mcp_apps` and streamed
  `Event(type="mcp_app")` frames, and rendered in Studio inside `sandbox="allow-scripts"`
  iframes with an injected Content-Security-Policy.
- **Studio A2UI 1.0 Basic Catalog renderer.** AgentShip Studio (`/studio`) now renders
  `a2ui` SSE frames and `InvokeResponse.a2ui` envelopes inline beneath the agent's prose reply,
  supporting progressive surface updates (`createSurface`, `updateComponents`, `updateDataModel`,
  `deleteSurface`), forms/buttons with live data-model binding, XSS escaping, and an `a2ui` badge.
- **A2UI 1.0 transport over REST, SSE, WebSocket, and A2A.** `InvokeResponse.a2ui` carries
  out-of-band A2UI 1.0 envelopes, SSE `:stream` and WebSocket `/live` emit typed `a2ui` frames,
  and A2A advertises `https://a2ui.org/a2a-extension/a2ui/v1.0` on Agent Cards while delivering
  A2UI envelopes as `DataPart` items (`metadata.mimeType: application/a2ui+json`) alongside prose.
- **A2UI 1.0 output channel in core and LangGraph (`a2ui: true`).** Agents can now opt into
  emitting validated A2UI 1.0 UI envelopes (`createSurface`, `updateComponents`,
  `updateDataModel`, `deleteSurface`) out-of-band via the `emit_a2ui` tool, carried on
  `Result.a2ui` and streamed `Event(type="a2ui")` frames while keeping prose replies free of JSON.
