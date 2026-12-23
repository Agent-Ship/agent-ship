"""Service-boundary tracing — the span a request gets before anything else happens.

Until now the first span of a trace was the agent's own root: authentication, rate limiting,
guardrails, serialisation — everything the service does before and after the agent — was
invisible, and the HTTP layer's ``x-trace-id`` was a random UUID unrelated to the trace in the
backend, so a support ticket quoting one could never find the other. This middleware is the
boundary: one ``http.request`` span per request (``ws.session`` per websocket), opened before
any app-owned middleware runs, and the request's trace id IS the span's trace id — one id end
to end, from the response header to the root of the tree.
"""

from __future__ import annotations

from agentship.observability import SpanKind, semconv

from ..context import bind_trace_id, reset_trace_id

#: HTTP methods/paths whose spans would be pure noise. Health checks outnumber real requests
#: in any deployment and a trace list full of them hides the traffic that matters.
_UNTRACED_PATHS = {"/health", "/healthz", "/ready", "/livez"}


class TracingMiddleware:
    """Open the boundary span for each request and align the trace id with it.

    Pure ASGI, constructed with the service's observer (or ``None``, in which case it passes
    through untouched — tracing is opt-in, never a tax on an untraced deployment).
    """

    def __init__(self, app, observer) -> None:
        """Wrap ``app``; ``observer`` is the observer spans are opened through."""
        self.app = app
        self._observer = observer

    async def __call__(self, scope, receive, send) -> None:
        """Open the boundary span, bind the trace id, run the request inside it."""
        if scope["type"] == "websocket":
            await self._websocket(scope, receive, send)
            return
        if scope["type"] != "http" or self._observer is None:
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if path in _UNTRACED_PATHS:
            await self.app(scope, receive, send)
            return

        attrs = {
            "http.request.method": scope.get("method", ""),
            "url.path": path,
            "server.address": _host(scope),
        }
        with self._observer.span(semconv.SPAN_HTTP_REQUEST, SpanKind.INTERNAL, attrs) as span:
            # The trace id the client sees IS the backend's trace id — one lookup key for the
            # whole system. An inbound x-request-id is still adopted for proxy correlation, but
            # only as a span attribute; it no longer mints the system's id.
            trace_id = self._observer.current_trace_id() or ""
            token = bind_trace_id(trace_id)
            try:
                await self.app(scope, receive, _status_stamping_send(send, span))
            finally:
                reset_trace_id(token)

    async def _websocket(self, scope, receive, send) -> None:
        """Open a ``ws.session`` span covering the socket's whole lifetime."""
        if self._observer is None:
            await self.app(scope, receive, send)
            return
        attrs = {
            "url.path": scope.get("path", ""),
            "server.address": _host(scope),
        }
        with self._observer.span(semconv.SPAN_WS_SESSION, SpanKind.INTERNAL, attrs):
            trace_id = self._observer.current_trace_id() or ""
            token = bind_trace_id(trace_id)
            try:
                await self.app(scope, receive, send)
            finally:
                reset_trace_id(token)


def _host(scope) -> str:
    """The Host header for the boundary span, or empty when absent."""
    for name, value in scope.get("headers", []):
        if name == b"host":
            return value.decode("latin-1")
    return ""


def _status_stamping_send(send, span):
    """Wrap ``send`` so the response's status code lands on the boundary span."""

    async def wrapped(message):
        if message["type"] == "http.response.start":
            status = message.get("status", 0)
            span.set_attribute("http.response.status_code", status)
            if status >= 500:
                span.set_error()
        await send(message)

    return wrapped
