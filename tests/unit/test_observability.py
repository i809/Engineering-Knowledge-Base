"""Observability: request IDs, JSON logs and Prometheus metrics."""

import json
import logging
import sys

from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient
from src.middlewares import RateLimitMiddleware, RequestContextMiddleware
from src.observability.logging import (
    REQUEST_ID_HEADER,
    JsonFormatter,
    RequestIdFilter,
    request_id_var,
)
from src.observability.metrics import REGISTRY, render_metrics


def sample(name, labels=None):
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


def test_json_formatter_includes_request_id_and_scrubs_secrets():
    token = request_id_var.set("req-1")
    try:
        try:
            raise RuntimeError("Bearer tok123456 failed")
        except RuntimeError:
            exc_info = sys.exc_info()
        record = logging.LogRecord(
            "rag.test",
            logging.ERROR,
            __file__,
            10,
            "provider key sk-live-abcdefghij rejected",
            (),
            exc_info,
        )
        payload = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)

    assert payload["request_id"] == "req-1"
    assert payload["level"] == "ERROR"
    rendered = json.dumps(payload)
    assert "sk-live-abcdefghij" not in rendered
    assert "tok123456" not in rendered
    assert "RuntimeError" in payload["exception"]


def test_request_id_filter_attaches_the_current_request_id():
    token = request_id_var.set("req-2")
    try:
        record = logging.LogRecord(
            "rag.test", logging.INFO, __file__, 1, "hello", (), None
        )
        assert RequestIdFilter().filter(record) is True
        assert record.request_id == "req-2"
    finally:
        request_id_var.reset(token)


async def test_request_context_propagates_ids_and_records_bounded_metrics():
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)

    @app.get("/known")
    async def known(request: Request):
        return {
            "request_id": request.state.request_id,
            "context": request_id_var.get(),
        }

    before = sample(
        "rag_http_requests_total",
        {"method": "GET", "path": "/known", "status": "200"},
    )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://t"
    ) as client:
        first = await client.get("/known", headers={REQUEST_ID_HEADER: "req-abc"})
        generated = await client.get("/known")
        bad = await client.get("/known", headers={REQUEST_ID_HEADER: "bad value/!"})
        missing = await client.get("/does/not/exist/secret-random-path")

    assert first.headers[REQUEST_ID_HEADER] == "req-abc"
    assert first.json() == {"request_id": "req-abc", "context": "req-abc"}
    generated_id = generated.headers[REQUEST_ID_HEADER]
    assert generated_id and generated_id != "req-abc"
    assert bad.headers[REQUEST_ID_HEADER] != "bad value/!"
    assert missing.status_code == 404
    assert missing.headers[REQUEST_ID_HEADER]
    assert (
        sample(
            "rag_http_requests_total",
            {"method": "GET", "path": "/known", "status": "200"},
        )
        == before + 3
    )
    assert (
        sample(
            "rag_http_requests_total",
            {"method": "GET", "path": "unmatched", "status": "404"},
        )
        >= 1
    )
    assert b"secret-random-path" not in render_metrics()


async def test_rate_limit_rejections_are_counted_with_a_safe_route_label():
    class Limiter:
        def __init__(self):
            self.calls = 0

        def allow(self, key):
            self.calls += 1
            return self.calls == 1

    app = FastAPI()

    @app.get("/limited")
    async def limited():
        return {"ok": True}

    app.add_middleware(RateLimitMiddleware, limiter=Limiter())
    app.add_middleware(RequestContextMiddleware)
    rejections_before = sample("rag_rate_limit_rejections_total")
    rejected_before = sample(
        "rag_http_requests_total",
        {"method": "GET", "path": "/limited", "status": "429"},
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://t"
    ) as client:
        assert (await client.get("/limited")).status_code == 200
        rejected = await client.get("/limited")

    assert rejected.status_code == 429
    assert rejected.headers[REQUEST_ID_HEADER]
    assert sample("rag_rate_limit_rejections_total") == rejections_before + 1
    assert (
        sample(
            "rag_http_requests_total",
            {"method": "GET", "path": "/limited", "status": "429"},
        )
        == rejected_before + 1
    )
