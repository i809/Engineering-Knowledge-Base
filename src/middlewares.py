import hashlib
import logging
import re
import secrets
import time
from typing import Iterable, Optional, Set

from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from src.observability.logging import REQUEST_ID_HEADER, request_id_var
from src.observability.metrics import (
    HTTP_REQUEST_DURATION_SECONDS,
    HTTP_REQUESTS_TOTAL,
    RATE_LIMIT_REJECTIONS_TOTAL,
)
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.routing import Match

logger = logging.getLogger(__name__)

VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
DEFAULT_EXEMPT_PATHS = {
    "/api/v1/health",
    "/metrics",
    "/docs",
    "/openapi.json",
    "/redoc",
}
MAX_API_KEY_HEADER_LENGTH = 512


def _request_id(value: Optional[str]) -> str:
    if value and VALID_REQUEST_ID.fullmatch(value):
        return value
    return secrets.token_hex(16)


def _route_path(scope) -> str:
    route = scope.get("route")
    if route is not None and getattr(route, "path", None):
        return route.path
    path = scope.get("path", "")
    app = scope.get("app")
    for candidate in getattr(app, "routes", []):
        candidate_path = getattr(candidate, "path", None)
        if not candidate_path:
            continue
        if "{" not in candidate_path:
            if candidate_path == path:
                return candidate_path
        elif candidate.matches(scope)[0] is Match.FULL:
            return candidate_path
    return "unmatched"


class RequestContextMiddleware:
    """Attach a safe request ID, structured access log and HTTP metrics.

    Implemented as pure ASGI so the request ID stays in the context while a
    streaming response body is generated, not only while headers are prepared.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = None
        for key, value in scope.get("headers", []):
            if key.lower() == b"x-request-id":
                incoming = value.decode("latin-1")
                break
        rid = _request_id(incoming)
        token = request_id_var.set(rid)
        scope.setdefault("state", {})["request_id"] = rid
        method = scope.get("method", "GET")
        started = time.perf_counter()
        status_code = 500

        async def send_with_request_id(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers", []))
                if not any(
                    key.lower() == REQUEST_ID_HEADER.lower().encode("latin-1")
                    for key, _ in headers
                ):
                    headers.append(
                        (
                            REQUEST_ID_HEADER.lower().encode("latin-1"),
                            rid.encode("latin-1"),
                        )
                    )
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            elapsed = time.perf_counter() - started
            path = _route_path(scope)
            HTTP_REQUESTS_TOTAL.labels(
                method=method, path=path, status=str(status_code)
            ).inc()
            HTTP_REQUEST_DURATION_SECONDS.labels(
                method=method, path=path
            ).observe(elapsed)
            logger.info(
                "%s %s -> %s in %.1fms", method, path, status_code, elapsed * 1000
            )
            request_id_var.reset(token)


def _key_bucket(api_key: str) -> str:
    """Hash the verified key so the raw secret is never stored in Redis."""
    digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    return f"key:{digest}"


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Fixed-window per-minute limit, keyed by verified API key or client address.

    A header is only trusted as a key identity when it matches a configured key;
    the Redis bucket uses a hash of that key. Missing, oversized, or invalid keys
    fall back to the peer address, so rotating fake headers cannot create fresh
    buckets. The limiter lives on app.state (Redis-backed when the API has a
    cache client). If Redis is down, requests pass: availability wins over cost
    control, and the outage is logged.
    """

    def __init__(
        self,
        app,
        limiter=None,
        enabled: bool = True,
        exempt_paths: Optional[Set[str]] = None,
        api_keys: Optional[Iterable[str]] = None,
    ):
        super().__init__(app)
        self._limiter = limiter
        self._enabled = enabled
        self._exempt = DEFAULT_EXEMPT_PATHS if exempt_paths is None else exempt_paths
        self._api_keys = tuple(key for key in (api_keys or ()) if key)

    def _bucket_identity(self, request: Request) -> str:
        given = request.headers.get("x-api-key")
        if given and len(given) <= MAX_API_KEY_HEADER_LENGTH:
            given_bytes = given.encode("utf-8")
            for expected in self._api_keys:
                if secrets.compare_digest(given_bytes, expected.encode("utf-8")):
                    return _key_bucket(given)
        client = request.client.host if request.client else "unknown"
        return f"ip:{client}"

    async def dispatch(self, request: Request, call_next):
        if not self._enabled or request.url.path in self._exempt:
            return await call_next(request)

        limiter = self._limiter or getattr(request.app.state, "rate_limiter", None)
        if limiter is None:
            return await call_next(request)

        key = self._bucket_identity(request)
        try:
            allowed = await run_in_threadpool(limiter.allow, key)
        except Exception as exc:  # noqa: BLE001 - a limiter outage must not block the API
            logger.warning("rate limiter unavailable, allowing request: %s", exc)
            allowed = True

        if not allowed:
            RATE_LIMIT_REJECTIONS_TOTAL.inc()
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded"},
                headers={"Retry-After": "60"},
            )
        return await call_next(request)



# What's missing and why:
# - These functions are not integrated into FastAPI middleware system
# - No automatic request/response logging or timing
# - No error handling or request tracing
# - Functions exist for future use when middleware integration is needed
#
# In production, these would be used via FastAPI middleware decorators
# or integrated into a proper BaseHTTPMiddleware class for automatic
# request logging, performance monitoring, and error tracking.


def log_request(method: str, path: str) -> None:
    """Simple request logging for Week 1."""
    logger.info(f"{method} {path}")


def log_error(error: str, method: str, path: str) -> None:
    """Simple error logging for Week 1."""
    logger.error(f"Error in {method} {path}: {error}")
