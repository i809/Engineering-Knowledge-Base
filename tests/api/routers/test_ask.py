import json


async def test_ask_answers_from_retrieved_sources(client, nim_client):
    response = await client.post("/api/v1/ask", json={"query": "How do I cut latency?"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Use wafer-scale memory. [1]"
    assert data["sources"] == ["https://cerebras.ai/blog/a"]
    assert data["chunks_used"] == 1
    assert data["search_mode"] == "hybrid"
    assert data["degraded"] is False
    # the original question reaches the LLM prompt
    assert "How do I cut latency?" in nim_client.generate_with_usage.call_args.args[0]


async def test_ask_reports_degraded_search(client, search_service):
    from src.services.search.service import SearchResult

    from tests.api.conftest import hit

    search_service.search.return_value = SearchResult(hits=[hit()], degraded=True)

    data = (await client.post("/api/v1/ask", json={"query": "latency"})).json()

    assert data["degraded"] is True
    assert data["search_mode"] == "bm25"


async def test_ask_with_no_results_skips_the_llm(client, search_service, nim_client):
    from src.services.search.service import SearchResult

    search_service.search.return_value = SearchResult(hits=[], confidence="unknown")

    data = (await client.post("/api/v1/ask", json={"query": "nothing here"})).json()

    assert data["chunks_used"] == 0
    assert data["sources"] == []
    nim_client.generate_with_usage.assert_not_called()


async def test_ask_with_low_confidence_skips_the_llm_and_citations(
    client, search_service, nim_client
):
    from src.services.search.service import NO_RELIABLE_ANSWER_TEXT, SearchResult

    from tests.api.conftest import hit

    search_service.search.return_value = SearchResult(
        hits=[hit()], degraded=False, confidence="low"
    )

    data = (await client.post("/api/v1/ask", json={"query": "weak match"})).json()

    assert data["answer"] == NO_RELIABLE_ANSWER_TEXT
    assert data["sources"] == []
    assert data["chunks_used"] == 0
    assert data["search_mode"] == "hybrid"
    nim_client.generate_with_usage.assert_not_called()


async def test_ask_answers_degraded_bm25_results_despite_unknown_confidence(
    client, search_service, nim_client
):
    from src.services.search.service import SearchResult

    from tests.api.conftest import hit

    search_service.search.return_value = SearchResult(
        hits=[hit()], degraded=True, confidence="unknown"
    )

    data = (await client.post("/api/v1/ask", json={"query": "latency"})).json()

    assert data["degraded"] is True
    assert data["chunks_used"] == 1
    assert data["sources"] == ["https://cerebras.ai/blog/a"]
    nim_client.generate_with_usage.assert_awaited_once()


async def test_ask_validation_errors(client):
    assert (await client.post("/api/v1/ask", json={"query": ""})).status_code == 422
    assert (await client.post("/api/v1/ask", json={})).status_code == 422
    assert (await client.post("/api/v1/ask", json={"query": "x", "top_k": 0})).status_code == 422


async def test_stream_emits_metadata_chunks_and_final_answer(client):
    response = await client.post("/api/v1/stream", json={"query": "How do I cut latency?"})

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[0]["sources"] == ["https://cerebras.ai/blog/a"]
    assert "".join(e["chunk"] for e in events if "chunk" in e) == "Use wafer-scale memory."
    assert events[-1] == {"answer": "Use wafer-scale memory.", "done": True}


async def test_stream_validation_errors(client):
    assert (await client.post("/api/v1/stream", json={"query": ""})).status_code == 422


async def test_ask_error_does_not_leak_exception_details(client, search_service):
    search_service.search.side_effect = RuntimeError("db password leaked")

    response = await client.post("/api/v1/ask", json={"query": "latency"})

    assert response.status_code == 500
    assert response.json()["detail"] == "Internal server error"
    assert "db password leaked" not in response.text


async def test_stream_error_emits_a_generic_error_event(client, search_service):
    search_service.search.side_effect = RuntimeError("db password leaked")

    response = await client.post("/api/v1/stream", json={"query": "latency"})

    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events == [{"error": "Internal server error", "code": "internal_error"}]
    assert "db password leaked" not in response.text


async def test_stream_low_confidence_emits_no_answer_without_generation(
    client, search_service
):
    from src.services.search.service import NO_RELIABLE_ANSWER_TEXT, SearchResult

    from tests.api.conftest import hit

    search_service.search.return_value = SearchResult(
        hits=[hit()], degraded=False, confidence="low"
    )

    response = await client.post("/api/v1/stream", json={"query": "weak match"})

    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events == [
        {"answer": NO_RELIABLE_ANSWER_TEXT, "sources": [], "done": True}
    ]


class FakeRedis:
    """Just enough of redis.Redis for the exact-match cache."""

    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value, ex=None):
        self.store[key] = value
        return True


def _use_cache(client, cache):
    from src import dependencies as deps
    from src.main import app

    app.dependency_overrides[deps.get_cache_client] = lambda: cache


async def test_cached_answer_is_reused_until_the_corpus_changes(client, search_service):
    """Changing sources or documents must not serve an answer built on the old corpus."""
    from src.config import Settings
    from src.observability.metrics import REGISTRY
    from src.services.cache.client import CacheClient

    hit_before = (
        REGISTRY.get_sample_value(
            "rag_cache_requests_total", {"cache": "response", "result": "hit"}
        )
        or 0.0
    )
    miss_before = (
        REGISTRY.get_sample_value(
            "rag_cache_requests_total", {"cache": "response", "result": "miss"}
        )
        or 0.0
    )
    version = {"token": "corpus-1"}
    _use_cache(
        client,
        CacheClient(FakeRedis(), Settings().redis, version_provider=lambda: version["token"]),
    )

    await client.post("/api/v1/ask", json={"query": "How do I cut latency?"})
    await client.post("/api/v1/ask", json={"query": "How do I cut latency?"})
    assert search_service.search.call_count == 1, "second identical question should hit the cache"

    version["token"] = "corpus-2"
    await client.post("/api/v1/ask", json={"query": "How do I cut latency?"})
    assert search_service.search.call_count == 2, "a changed corpus must miss the cache"
    assert (
        REGISTRY.get_sample_value(
            "rag_cache_requests_total", {"cache": "response", "result": "hit"}
        )
        or 0.0
    ) == hit_before + 1
    assert (
        REGISTRY.get_sample_value(
            "rag_cache_requests_total", {"cache": "response", "result": "miss"}
        )
        or 0.0
    ) == miss_before + 2


async def test_redis_failure_does_not_break_ask(client, search_service, nim_client):
    import redis

    class BrokenRedis:
        def get(self, *args, **kwargs):
            raise redis.ConnectionError("redis is down")

        def set(self, *args, **kwargs):
            raise redis.ConnectionError("redis is down")

    from src.config import Settings
    from src.services.cache.client import CacheClient

    _use_cache(client, CacheClient(BrokenRedis(), Settings().redis, version_provider=lambda: "v"))

    response = await client.post("/api/v1/ask", json={"query": "How do I cut latency?"})

    assert response.status_code == 200
    assert response.json()["answer"] == "Use wafer-scale memory. [1]"


async def test_langfuse_outage_does_not_break_ask(client, nim_client):
    from src import dependencies as deps
    from src.config import Settings
    from src.main import app
    from src.services.langfuse.client import LangfuseTracer

    class BrokenLangfuse:
        def start_as_current_observation(self, **kwargs):
            raise RuntimeError("langfuse is unreachable")

        def flush(self):
            raise RuntimeError("langfuse is unreachable")

    tracer = LangfuseTracer(Settings())
    tracer.client = BrokenLangfuse()
    app.dependency_overrides[deps.get_langfuse_tracer] = lambda: tracer

    response = await client.post("/api/v1/ask", json={"query": "How do I cut latency?"})

    assert response.status_code == 200
    assert response.json()["answer"] == "Use wafer-scale memory. [1]"
