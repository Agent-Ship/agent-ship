"""``create_app`` — assemble the runtime-service FastAPI app with its middleware stack.

The middleware are mounted in one documented order (outermost → innermost):

    CORS → SecurityHeaders (+ trace id) → ProblemFallback → Auth (+ TenantScope) → router

so a request is CORS-checked, stamped, rate-limited (when enabled, P04 C5), and
authenticated *before* any route runs, and a CORS preflight (``OPTIONS``) short-circuits at
the outermost layer without ever reaching authentication. Error handlers render every
failure as RFC-9457 problem+json. The agent/discovery/task routers are attached here as
they land (P04 C1); this module owns the wiring, not the routes.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from agentship.auth import AuthProvider
from fastapi import FastAPI
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from starlette.middleware.cors import CORSMiddleware

from .build_info import build_info
from .errors import install_error_handlers
from .metrics import PROMETHEUS_CONTENT_TYPE, render_prometheus_metrics
from .middleware import (
    AuthMiddleware,
    ProblemFallbackMiddleware,
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
    TracingMiddleware,
)
from .registry import AgentRegistry
from .routers import (
    a2a_router,
    agents_router,
    assets_router,
    live_router,
    studio_router,
    tasks_router,
    voice_router,
)
from .routers.tasks import TaskStore


def create_app(
    *,
    auth: AuthProvider,
    agents: AgentRegistry | None = None,
    cors_origins: Sequence[str] = (),
    hsts: bool = False,
    rate_limit: bool = False,
    requests_per_second: float = 10.0,
    rate_limit_burst: int = 20,
    title: str = "AgentShip",
    observer=None,
) -> FastAPI:
    """Build the runtime-service app authenticated by ``auth`` serving ``agents``.

    ``agents`` is the catalog the v1 routes invoke and discover (an empty registry when
    omitted). ``cors_origins`` is an explicit allow-list (never ``*`` with credentials);
    ``hsts`` turns on Strict-Transport-Security for a TLS deployment. ``rate_limit`` enables
    the optional in-process token-bucket limiter (off by default — a gateway-free safety
    net only; real rate-limiting is agentgateway's job). The returned app already has a
    public ``GET /healthz`` liveness probe, the public ``GET /studio`` debug UI, the v1
    agent + task routers, and the problem+json error handlers installed.
    """
    # /docs and /redoc are rebuilt by hand below rather than taken from FastAPI's
    # defaults, for one reason: the default pages hard-code FastAPI's own favicon, so a
    # tab of AgentShip API docs was branded as somebody else's project. Same URLs, same
    # Swagger/ReDoc assets — only the favicon differs.
    app = FastAPI(title=title, docs_url=None, redoc_url=None)
    app.state.agents = agents if agents is not None else AgentRegistry()
    app.state.tasks = TaskStore()
    install_error_handlers(app)

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, object]:
        """Unauthenticated liveness probe, carrying which build is answering.

        The build stamp and package versions are here so a caller can tell *what code*
        is running without shelling into the container — the question "is this the
        latest?" should be answerable from outside.
        """
        return {"status": "ok", **build_info()}

    @app.get("/readyz", include_in_schema=False)
    async def readyz() -> JSONResponse:
        """Unauthenticated readiness probe; checks ``AGENTSHIP_DATA_DIR`` is writable when set."""
        data_dir = os.environ.get("AGENTSHIP_DATA_DIR", "").strip()
        if data_dir:
            path = Path(data_dir)
            if not path.is_dir() or not os.access(path, os.W_OK):
                return JSONResponse(
                    status_code=503,
                    content={
                        "status": "not_ready",
                        "reason": f"AGENTSHIP_DATA_DIR {data_dir!r} is not a writable directory",
                    },
                )
        return JSONResponse(
            status_code=200,
            content={
                "status": "ready",
                "agents": len(app.state.agents),
                "data_dir": data_dir or None,
            },
        )

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> PlainTextResponse:
        """Unauthenticated Prometheus metrics endpoint for KEDA and cluster scraping."""
        body = await render_prometheus_metrics(app)
        return PlainTextResponse(body, media_type=PROMETHEUS_CONTENT_TYPE)

    @app.get("/docs", include_in_schema=False)
    async def swagger_ui() -> HTMLResponse:
        """Swagger UI, wearing the AgentShip favicon."""
        return get_swagger_ui_html(
            openapi_url="/openapi.json",
            title=f"{title} — API",
            swagger_favicon_url="/favicon.svg",
        )

    @app.get("/redoc", include_in_schema=False)
    async def redoc_ui() -> HTMLResponse:
        """ReDoc, wearing the AgentShip favicon."""
        return get_redoc_html(
            openapi_url="/openapi.json",
            title=f"{title} — API",
            redoc_favicon_url="/favicon.svg",
        )

    app.include_router(agents_router)
    app.include_router(assets_router)
    app.include_router(live_router)
    app.include_router(voice_router)
    app.include_router(studio_router)
    app.include_router(tasks_router)
    app.include_router(a2a_router)

    # Mount inner → outer. add_middleware makes each call the new outermost layer, so the
    # last call (CORS) runs first on a request and the first call (Auth) runs last. The
    # resulting request-path order is
    # CORS → SecurityHeaders → ProblemFallback → RateLimit → Auth → router.
    app.add_middleware(AuthMiddleware, auth=auth)
    app.add_middleware(
        RateLimitMiddleware,
        enabled=rate_limit,
        requests_per_second=requests_per_second,
        burst=rate_limit_burst,
    )
    # Directly inside SecurityHeaders: an exception escaping ANY inner layer (auth, rate
    # limit, a route) becomes problem+json here, so the response still travels back out
    # through SecurityHeaders and is stamped like any other. Starlette's own
    # ServerErrorMiddleware is outside everything the app mounts and cannot be.
    app.add_middleware(ProblemFallbackMiddleware)
    app.add_middleware(SecurityHeadersMiddleware, hsts=hsts)
    # The boundary span wraps everything inside it — headers, fallback, auth — so the trace's
    # first row is the request itself, and the x-trace-id it binds is the backend's own id.
    # The observer is the catalog's own when not passed: one provider, one pipeline, no drift.
    if observer is None:
        observer = _catalog_observer(app.state.agents)
    app.add_middleware(TracingMiddleware, observer=observer)
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_credentials=True,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["authorization", "content-type", "x-api-key"],
        )
    return app


def _catalog_observer(agents) -> object | None:
    """The observer of any agent in the catalog, or ``None`` when tracing is off everywhere.

    Every agent built with the same observability config shares the provider behind its
    observer, so any one of them is the right factory for boundary spans.
    """
    try:
        for agent in agents:
            observer = getattr(agent, "observer", None)
            if observer is not None and type(observer).__name__ != "NoOpObserver":
                return observer
    except Exception:  # noqa: BLE001 - a catalog oddity must never cost the app its startup
        return None
    return None
