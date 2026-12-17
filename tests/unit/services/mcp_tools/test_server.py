"""MCP tools: search shape, sub-question limits, document reads and key verifier.

The in-memory client exercises the real protocol layer; HTTP auth is covered in
tests/integration/test_mcp_auth.py because in-memory connections carry no bearer
token.
"""

from mcp import Client
from src.config import AuthSettings, MCPSettings, Settings
from src.observability.metrics import REGISTRY
from src.services.ingestion.manager import AddResult
from src.services.langfuse.client import LangfuseTracer
from src.services.mcp.server import StaticKeyVerifier, build_server, transport_security
from src.services.search.service import QueryResult, SearchResult


class FakeSearchService:
    def __init__(self, hits, confidence="ok", degraded=False):
        self.hits = hits
        self.confidence = confidence
        self.degraded = degraded
        self.calls = []

    def search(self, queries, top_k=10, source_domain=None):
        self.calls.append((list(queries), top_k, source_domain))
        groups = [
            QueryResult(
                query=query,
                hits=list(self.hits),
                degraded=self.degraded,
                confidence=self.confidence,
            )
            for query in queries
        ]
        return SearchResult(
            hits=list(self.hits),
            degraded=self.degraded,
            confidence=self.confidence,
            groups=groups,
        )


class FakeRepo:
    def __init__(self):
        self.documents = {}
        self.disabled = []
        self.sources = [
            {
                "name": "Example",
                "domain": "example.com",
                "enabled": True,
                "document_count": 2,
                "last_run_at": None,
                "last_error": None,
            }
        ]

    def get_document(self, url):
        return self.documents.get(url)

    def list_sources(self):
        return self.sources

    def set_source_enabled(self, domain, enabled):
        if domain != "example.com":
            return False
        self.disabled.append((domain, enabled))
        return True


class FakeManager:
    def __init__(self):
        self.added = []

    def add_by_url(self, url):
        self.added.append(url)
        return AddResult(domain="example.com", queued=True)

    def resolve_name(self, name):
        return "example.com"


def make_settings():
    return Settings(
        auth=AuthSettings(reader_key="reader-key", admin_key="admin-key"),
        mcp=MCPSettings(public_url="http://testserver/mcp"),
    )


def make_server(search=None, repo=None, manager=None, tracer=None):
    return build_server(
        make_settings(),
        search or FakeSearchService([]),
        repo or FakeRepo(),
        manager or FakeManager(),
        tracer=tracer,
    )


HITS = [
    {
        "title": "Latency notes",
        "content_url": "https://example.com/latency",
        "source_domain": "example.com",
        "heading": "Batching",
        "chunk_text": "Batch requests to cut round trips.",
        "rerank_score": 0.81,
    }
]


async def test_search_returns_cited_hits_and_batches_sub_questions_in_one_call():
    search = FakeSearchService(HITS)
    server = make_server(search=search)
    async with Client(server) as client:
        result = await client.call_tool(
            "search_documents",
            {"queries": ["How does batching reduce latency?", "What are the trade-offs?"]},
        )

    assert not result.is_error
    payload = result.structured_content["result"]
    assert payload["low_confidence"] is False
    assert [block["query"] for block in payload["results"]] == [
        "How does batching reduce latency?",
        "What are the trade-offs?",
    ]
    hit = payload["results"][0]["hits"][0]
    assert hit["title"] == "Latency notes"
    assert hit["url"] == "https://example.com/latency"
    assert hit["rerank_score"] == 0.81
    assert search.calls == [
        (["How does batching reduce latency?", "What are the trade-offs?"], 5, None)
    ]


async def test_search_flags_low_confidence_and_passes_source_filter():
    search = FakeSearchService(HITS, confidence="low")
    server = make_server(search=search)
    async with Client(server) as client:
        result = await client.call_tool(
            "search_documents", {"queries": ["latency"], "source": "example.com"}
        )

    assert result.structured_content["result"]["low_confidence"] is True
    assert search.calls == [(["latency"], 5, "example.com")]


async def test_search_preserves_per_question_groups_and_top_k_limit():
    class GroupedSearch:
        def __init__(self):
            self.calls = []

        def search(self, queries, top_k=10, source_domain=None):
            self.calls.append((list(queries), top_k, source_domain))
            first_hits = [
                {**HITS[0], "id": f"h{i}", "content_url": f"https://example.com/{i}"}
                for i in range(7)
            ]
            return SearchResult(
                hits=first_hits,
                degraded=True,
                confidence="low",
                groups=[
                    QueryResult(
                        query="first", hits=first_hits, degraded=False, confidence="ok"
                    ),
                    QueryResult(query="second", hits=[], degraded=True, confidence="low"),
                ],
            )

    search = GroupedSearch()
    server = make_server(search=search)
    async with Client(server) as client:
        result = await client.call_tool("search_documents", {"queries": ["first", "second"]})

    payload = result.structured_content["result"]
    assert search.calls == [(["first", "second"], 5, None)]
    assert [block["confidence"] for block in payload["results"]] == ["ok", "low"]
    assert [block["degraded"] for block in payload["results"]] == [False, True]
    assert payload["low_confidence"] is True
    assert payload["degraded"] is True
    assert len(payload["results"][0]["hits"]) == 5
    assert payload["results"][1]["hits"] == []


async def test_search_rejects_more_than_four_or_blank_sub_questions():
    server = make_server()
    async with Client(server) as client:
        too_many = await client.call_tool(
            "search_documents", {"queries": ["a", "b", "c", "d", "e"]}
        )
        blank = await client.call_tool("search_documents", {"queries": ["  "]})

    assert too_many.is_error
    assert blank.is_error


async def test_get_document_joins_headings_and_returns_full_text():
    repo = FakeRepo()
    repo.documents["https://example.com/doc"] = {
        "url": "https://example.com/doc",
        "title": "Doc",
        "source_domain": "example.com",
        "content_type": "documentation",
        "authors": ["Ada"],
        "published_date": None,
        "chunks": [
            {"heading": "Intro", "text": "First.", "is_diagram": False, "image_url": None},
            {"heading": None, "text": "Second.", "is_diagram": False, "image_url": None},
        ],
    }
    server = make_server(repo=repo)
    async with Client(server) as client:
        result = await client.call_tool(
            "get_document", {"url": "https://example.com/doc"}
        )
        missing = await client.call_tool(
            "get_document", {"url": "https://example.com/missing"}
        )

    payload = result.structured_content["result"]
    assert payload["text"] == "Intro\nFirst.\n\nSecond."
    assert payload["source"] == "example.com"
    assert missing.is_error


async def test_list_sources_returns_source_rows():
    server = make_server()
    async with Client(server) as client:
        result = await client.call_tool("list_sources", {})

    assert result.structured_content["result"][0]["domain"] == "example.com"


async def test_admin_tools_refused_without_an_access_token():
    server = make_server()
    async with Client(server) as client:
        add = await client.call_tool(
            "add_source", {"url": "https://example.com/new"}
        )
        disable = await client.call_tool("disable_source", {"domain": "example.com"})

    assert add.is_error
    assert disable.is_error
    assert "Admin key required" in str(add.content)
    assert "Admin key required" in str(disable.content)


async def test_verifier_maps_reader_and_admin_keys_to_scopes():
    verifier = StaticKeyVerifier("reader-key", "admin-key", "http://testserver/mcp")

    reader = await verifier.verify_token("reader-key")
    admin = await verifier.verify_token("admin-key")
    stranger = await verifier.verify_token("other-key")

    assert reader.scopes == ["read"]
    assert "admin" not in reader.scopes
    assert admin.scopes == ["read", "admin"]
    assert stranger is None


def test_transport_security_allows_the_public_host_and_loopback():
    local = transport_security("http://127.0.0.1:8765/mcp")
    assert {"127.0.0.1:8765", "127.0.0.1:*", "localhost:*", "[::1]:*"} <= set(
        local.allowed_hosts
    )

    deployed = transport_security("https://mcp.example.com/mcp")
    assert {"mcp.example.com", "mcp.example.com:*"} <= set(deployed.allowed_hosts)


class FakeSpan:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.updates = []
        self.ended = 0

    def update(self, **kwargs):
        self.updates.append(kwargs)

    def end(self):
        self.ended += 1


class FakeLangfuseClient:
    def __init__(self):
        self.observations = []

    def start_observation(self, **kwargs):
        span = FakeSpan(**kwargs)
        self.observations.append(span)
        return span


def traced_client():
    tracer = LangfuseTracer.__new__(LangfuseTracer)
    tracer.client = FakeLangfuseClient()
    return tracer


async def test_search_documents_emits_a_scrubbed_span_and_tool_metrics():
    tracer = traced_client()
    search = FakeSearchService(HITS)
    ok_before = (
        REGISTRY.get_sample_value(
            "rag_mcp_tool_calls_total",
            {"tool": "search_documents", "status": "ok"},
        )
        or 0.0
    )
    server = make_server(search=search, tracer=tracer)
    async with Client(server) as client:
        result = await client.call_tool(
            "search_documents",
            {
                "queries": ["latency sk-live-abcdefghij"],
                "source": "example.com",
            },
        )

    assert not result.is_error
    assert len(tracer.client.observations) == 1
    observation = tracer.client.observations[0]
    assert observation.kwargs["name"] == "mcp.search_documents"
    assert "sk-live-abcdefghij" not in str(observation.kwargs)
    assert observation.kwargs["input"]["queries"] == ["latency [redacted]"]
    assert observation.kwargs["metadata"] == {"tool": "search_documents"}
    assert observation.ended == 1

    update = observation.updates[0]
    assert update["output"] == {
        "result_count": 1,
        "hit_counts": [1],
        "confidence": ["ok"],
        "low_confidence": False,
        "degraded": False,
    }
    assert update["metadata"]["tool"] == "search_documents"
    assert update["metadata"]["source"] == "example.com"
    assert update["metadata"]["latency_ms"] >= 0
    assert "level" not in update
    assert (
        REGISTRY.get_sample_value(
            "rag_mcp_tool_calls_total",
            {"tool": "search_documents", "status": "ok"},
        )
        or 0.0
    ) == ok_before + 1


async def test_failed_tool_emits_an_error_span_and_error_metric():
    tracer = traced_client()
    error_before = (
        REGISTRY.get_sample_value(
            "rag_mcp_tool_calls_total",
            {"tool": "get_document", "status": "error"},
        )
        or 0.0
    )
    server = make_server(tracer=tracer)
    async with Client(server) as client:
        result = await client.call_tool(
            "get_document", {"url": "https://example.com/missing"}
        )

    assert result.is_error
    observation = tracer.client.observations[0]
    assert observation.ended == 1
    update = observation.updates[0]
    assert update["level"] == "ERROR"
    assert update["output"] == {"error": "ToolError"}
    assert update["status_message"] == "ToolError"
    assert (
        REGISTRY.get_sample_value(
            "rag_mcp_tool_calls_total",
            {"tool": "get_document", "status": "error"},
        )
        or 0.0
    ) == error_before + 1
