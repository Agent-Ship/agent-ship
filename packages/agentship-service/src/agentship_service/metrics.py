"""Prometheus text-format metrics for KEDA worker scaling and cluster monitoring (issue #109).

Exposes a minimal, zero-dependency Prometheus exposition payload at ``GET /metrics`` so
Prometheus and KEDA can scale background-task workers from zero on ``agentship_tasks_pending``
without adding a third-party metrics SDK dependency.
"""

from __future__ import annotations

import inspect
from typing import Any

from fastapi import FastAPI

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


async def _task_status_counts(store: Any) -> tuple[dict[str, int], int]:
    """Read task status counts from ``store`` (sync or async), failing open on errors."""
    getter = getattr(store, "status_counts", None)
    if getter is None:
        return {}, 0
    try:
        result = getter()
        if inspect.isawaitable(result):
            result = await result
        return dict(result), 0
    except Exception:  # noqa: BLE001 - metrics scrape must never crash the runtime
        return {}, 1


async def render_prometheus_metrics(app: FastAPI) -> str:
    """Render AgentShip runtime gauges in Prometheus text exposition format."""
    counts, scrape_errors = await _task_status_counts(app.state.tasks)
    pending = counts.get("pending", 0) + counts.get("queued", 0)
    running = counts.get("running", 0)
    agents_loaded = len(app.state.agents)

    lines = [
        "# HELP agentship_tasks_pending Number of queued or pending background tasks.",
        "# TYPE agentship_tasks_pending gauge",
        f"agentship_tasks_pending {pending}",
        "# HELP agentship_tasks_running Number of currently running background tasks.",
        "# TYPE agentship_tasks_running gauge",
        f"agentship_tasks_running {running}",
        "# HELP agentship_agents_loaded Number of agents loaded in the runtime registry.",
        "# TYPE agentship_agents_loaded gauge",
        f"agentship_agents_loaded {agents_loaded}",
        "# HELP agentship_metrics_scrape_errors_total Task store errors during metrics scrape.",
        "# TYPE agentship_metrics_scrape_errors_total counter",
        f"agentship_metrics_scrape_errors_total {scrape_errors}",
    ]
    return "\n".join(lines) + "\n"
