"""Redis-backed rate limiting: N requests per minute, 429 with Retry-After, health exempt."""

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from src.middlewares import RateLimitMiddleware


class FakeLimiter:
    """Counts hits per key in a fixed window; the real one uses Redis INCR + EXPIRE."""

    def __init__(self, limit):
        self.limit, self.hits, self.keys = limit, {}, []

    def allow(self, key: str) -> bool:
        self.keys.append(key)
        self.hits[key] = self.hits.get(key, 0) + 1
        return self.hits[key] <= self.limit


def limiter_app(limiter, api_keys=None):
    app = FastAPI()

    @app.get("/api/v1/ask")
    async def ask():
        return {"ok": True}

    @app.get("/api/v1/health")
    async def health():
        return {"ok": True}

    app.add_middleware(
        RateLimitMiddleware,
        limiter=limiter,
        exempt_paths={"/api/v1/health"},
        api_keys=api_keys,
    )
    return app


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def test_requests_over_the_limit_get_429_with_retry_after():
    limiter = FakeLimiter(limit=2)

    async with AsyncClient(transport=ASGITransport(app=limiter_app(limiter)), base_url="http://t") as c:
        assert (await c.get("/api/v1/ask")).status_code == 200
        assert (await c.get("/api/v1/ask")).status_code == 200
        blocked = await c.get("/api/v1/ask")

    assert blocked.status_code == 429
    assert blocked.headers["retry-after"] == "60"


async def test_health_probes_are_exempt_so_a_load_balancer_never_gets_429():
    limiter = FakeLimiter(limit=1)

    async with AsyncClient(transport=ASGITransport(app=limiter_app(limiter)), base_url="http://t") as c:
        for _ in range(5):
            assert (await c.get("/api/v1/health")).status_code == 200

    assert limiter.keys == []


async def test_different_api_keys_are_counted_separately():
    limiter = FakeLimiter(limit=1)

    async with AsyncClient(
        transport=ASGITransport(app=limiter_app(limiter, api_keys={"a", "b"})), base_url="http://t"
    ) as c:
        assert (await c.get("/api/v1/ask", headers={"X-API-Key": "a"})).status_code == 200
        assert (await c.get("/api/v1/ask", headers={"X-API-Key": "b"})).status_code == 200
        assert (await c.get("/api/v1/ask", headers={"X-API-Key": "a"})).status_code == 429


async def test_a_failing_limiter_never_blocks_a_request():
    class BrokenLimiter:
        def allow(self, key):
            raise RuntimeError("redis is down")

    async with AsyncClient(
        transport=ASGITransport(app=limiter_app(BrokenLimiter())), base_url="http://t"
    ) as c:
        assert (await c.get("/api/v1/ask")).status_code == 200


async def test_invalid_or_rotating_keys_share_the_client_ip_bucket():
    """Unverified keys must not create fresh buckets: fall back to the client address."""
    limiter = FakeLimiter(limit=1)

    async with AsyncClient(
        transport=ASGITransport(app=limiter_app(limiter, api_keys={"reader-key", "admin-key"})),
        base_url="http://t",
    ) as c:
        assert (await c.get("/api/v1/ask", headers={"X-API-Key": "fake-1"})).status_code == 200
        assert (await c.get("/api/v1/ask", headers={"X-API-Key": "fake-2"})).status_code == 429
        assert (await c.get("/api/v1/ask")).status_code == 429

    assert set(limiter.keys) == {"ip:127.0.0.1"}


async def test_valid_keys_are_bucketed_by_a_hash_not_the_raw_secret():
    limiter = FakeLimiter(limit=1)
    keys = {"reader-key", "admin-key"}

    async with AsyncClient(
        transport=ASGITransport(app=limiter_app(limiter, api_keys=keys)),
        base_url="http://t",
    ) as c:
        assert (await c.get("/api/v1/ask", headers={"X-API-Key": "reader-key"})).status_code == 200
        assert (await c.get("/api/v1/ask", headers={"X-API-Key": "admin-key"})).status_code == 200
        assert (await c.get("/api/v1/ask", headers={"X-API-Key": "reader-key"})).status_code == 429

    unique = set(limiter.keys)
    assert len(unique) == 2
    assert all(key.startswith("key:") for key in unique)
    assert all("reader-key" not in key and "admin-key" not in key for key in unique)


async def test_oversized_key_header_is_treated_as_unverified():
    limiter = FakeLimiter(limit=1)

    async with AsyncClient(
        transport=ASGITransport(app=limiter_app(limiter, api_keys={"reader-key"})),
        base_url="http://t",
    ) as c:
        await c.get("/api/v1/ask", headers={"X-API-Key": "x" * 1024})

    assert limiter.keys == ["ip:127.0.0.1"]
