async def test_search_returns_hits_with_citation_fields(client, search_service):
    response = await client.post(
        "/api/v1/knowledge/hybrid-search", json={"query": "reduce latency", "top_k": 5}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["total_hits"] == 1
    hit = data["hits"][0]
    assert hit["content_url"] == "https://cerebras.ai/blog/a"
    assert hit["source_domain"] == "cerebras.ai"
    assert hit["rerank_score"] == 0.9
    assert data["degraded"] is False
    assert data["confidence"] == "ok"
    search_service.search.assert_called_once()
    assert search_service.search.call_args.args[0] == ["reduce latency"]


async def test_search_passes_source_filter(client, search_service):
    await client.post(
        "/api/v1/knowledge/hybrid-search", json={"query": "latency", "source_domain": "cerebras.ai"}
    )

    assert search_service.search.call_args.kwargs["source_domain"] == "cerebras.ai"


async def test_degraded_search_is_flagged(client, search_service):
    from src.services.search.service import SearchResult

    search_service.search.return_value = SearchResult(hits=[], degraded=True, confidence="unknown")

    data = (await client.post("/api/v1/knowledge/hybrid-search", json={"query": "latency"})).json()

    assert data["degraded"] is True
    assert data["confidence"] == "unknown"
    assert data["hits"] == []


async def test_search_validation_errors(client):
    assert (await client.post("/api/v1/knowledge/hybrid-search", json={"query": ""})).status_code == 422
    assert (await client.post("/api/v1/knowledge/hybrid-search", json={})).status_code == 422
    assert (
        await client.post("/api/v1/knowledge/hybrid-search", json={"query": "x", "top_k": 0})
    ).status_code == 422
