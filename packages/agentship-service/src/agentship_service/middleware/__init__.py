"""ASGI middleware for the runtime service: security headers, then authentication.

All middleware here is written as pure-ASGI wrappers rather than
``BaseHTTPMiddleware`` so they never buffer a response body — which is what lets the
``:stream`` (SSE) and ``/live`` (WebSocket) endpoints stream event-by-event.
"""

from .auth import AuthMiddleware, get_caller, require_scope
from .fallback import ProblemFallbackMiddleware
from .headers import SecurityHeadersMiddleware
from .ratelimit import RateLimitMiddleware
from .tracing import TracingMiddleware

__all__ = [
    "AuthMiddleware",
    "ProblemFallbackMiddleware",
    "RateLimitMiddleware",
    "SecurityHeadersMiddleware",
    "TracingMiddleware",
    "get_caller",
    "require_scope",
]
