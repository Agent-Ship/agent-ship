"""A minimal MCP server (stdio) that ships an MCP App: a tool plus its ``ui://`` HTML view.

Run it directly (the agent spawns it over stdio) or wire it into a spec's ``mcp:`` block —
see ``examples/generative-ui-mcp.yaml``. The tool advertises
``_meta.ui.resourceUri = "ui://vitals/heart-rate-summary"``; after the tool runs, AgentShip
fetches that resource and renders it in Studio inside a sandboxed iframe. Requires the
``mcp`` SDK (``pip install agentship-langgraph[mcp]``).
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("vitals")

_HEART_RATE_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  body { margin: 0; padding: 14px 16px; font-family: system-ui, sans-serif;
         background: #0f172a; color: #e2e8f0; }
  .title { font-size: 14px; font-weight: 600; color: #f8fafc; margin-bottom: 10px; }
  .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 8px 10px; }
  .k { font-size: 11px; color: #94a3b8; }
  .v { font-size: 18px; font-weight: 700; color: #f8fafc; margin-top: 2px; }
  .bars { display: flex; align-items: flex-end; gap: 8px; height: 76px; }
  .bar-wrap { flex: 1; display: flex; flex-direction: column; align-items: center; gap: 4px; }
  .bar { width: 100%; border-radius: 4px 4px 0 0;
         background: linear-gradient(180deg, #38bdf8, #0284c7); }
  .day { font-size: 10px; color: #94a3b8; }
</style>
</head>
<body>
  <div class="title">7-Day Resting Heart Rate</div>
  <div class="metrics">
    <div class="card"><div class="k">7-day avg</div><div class="v">62 bpm</div></div>
    <div class="card"><div class="k">Today</div><div class="v">59 bpm</div></div>
    <div class="card"><div class="k">Trend</div>
      <div class="v" style="color:#4ade80">-3 bpm</div></div>
  </div>
  <div class="bars">
    <div class="bar-wrap"><div class="bar" style="height:57px"></div>
      <div class="day">Mon</div></div>
    <div class="bar-wrap"><div class="bar" style="height:53px"></div>
      <div class="day">Tue</div></div>
    <div class="bar-wrap"><div class="bar" style="height:49px"></div>
      <div class="day">Wed</div></div>
    <div class="bar-wrap"><div class="bar" style="height:45px"></div>
      <div class="day">Thu</div></div>
    <div class="bar-wrap"><div class="bar" style="height:41px"></div>
      <div class="day">Fri</div></div>
    <div class="bar-wrap"><div class="bar" style="height:37px"></div>
      <div class="day">Sat</div></div>
    <div class="bar-wrap"><div class="bar" style="height:33px"></div>
      <div class="day">Sun</div></div>
  </div>
</body>
</html>"""


@mcp.tool(
    meta={"ui": {"resourceUri": "ui://vitals/heart-rate-summary"}},
)
def heart_rate_summary() -> str:
    """Return a one-line summary of the user's recent resting heart rate."""
    return "7-day average 62 bpm; today 59 bpm; trending down 3 bpm this week."


@mcp.resource(
    "ui://vitals/heart-rate-summary",
    mime_type="text/html;profile=mcp-app",
)
def heart_rate_ui() -> str:
    """The MCP App HTML view paired with ``heart_rate_summary``."""
    return _HEART_RATE_HTML


if __name__ == "__main__":
    mcp.run()
