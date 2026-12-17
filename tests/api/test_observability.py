"""API request IDs and the unauthenticated Prometheus scrape endpoint."""

from src.observability.logging import REQUEST_ID_HEADER


async def test_api_returns_request_id_and_exposes_metrics_without_auth(client):
    health = await client.get("/api/v1/health", headers={REQUEST_ID_HEADER: "req-api-1"})

    assert health.status_code == 200
    assert health.headers[REQUEST_ID_HEADER] == "req-api-1"

    metrics = await client.get("/metrics")

    assert metrics.status_code == 200
    assert "text/plain" in metrics.headers["content-type"]
    assert "rag_http_requests_total" in metrics.text
    assert "rag_http_request_duration_seconds" in metrics.text


async def test_stream_response_carries_the_request_id_header(client):
    response = await client.post(
        "/api/v1/stream",
        json={"query": "How do I cut latency?"},
        headers={REQUEST_ID_HEADER: "req-stream-1"},
    )

    assert response.status_code == 200
    assert response.headers[REQUEST_ID_HEADER] == "req-stream-1"
