"""Prometheus metrics for the API and service processes.

Labels stay bounded (route templates, fixed outcomes); query text, URLs, API
keys and user identifiers are never labels.
"""

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

REGISTRY = CollectorRegistry()

_LATENCY_BUCKETS = (
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
    180.0,
    240.0,
)

HTTP_REQUESTS_TOTAL = Counter(
    "rag_http_requests_total",
    "HTTP requests by method, route template and status code.",
    ["method", "path", "status"],
    registry=REGISTRY,
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "rag_http_request_duration_seconds",
    "HTTP request duration in seconds by method and route template.",
    ["method", "path"],
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)
RATE_LIMIT_REJECTIONS_TOTAL = Counter(
    "rag_rate_limit_rejections_total",
    "Requests rejected by the rate limiter with 429.",
    registry=REGISTRY,
)
SEARCH_REQUESTS_TOTAL = Counter(
    "rag_search_requests_total",
    "Search requests by degraded flag and confidence.",
    ["degraded", "confidence"],
    registry=REGISTRY,
)
SEARCH_DURATION_SECONDS = Histogram(
    "rag_search_duration_seconds",
    "Search latency in seconds.",
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)
MODAL_REQUEST_DURATION_SECONDS = Histogram(
    "rag_modal_request_duration_seconds",
    "Modal HTTP request duration in seconds by operation.",
    ["operation"],
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)
MODAL_FAILURES_TOTAL = Counter(
    "rag_modal_failures_total",
    "Failed Modal HTTP requests by operation and reason.",
    ["operation", "reason"],
    registry=REGISTRY,
)
MODAL_REQUESTS_IN_FLIGHT = Gauge(
    "rag_modal_requests_in_flight",
    "Modal HTTP requests currently in flight.",
    registry=REGISTRY,
)
MODAL_QUEUE_WAIT_SECONDS = Histogram(
    "rag_modal_queue_wait_seconds",
    "Time spent waiting for a Modal concurrency slot by operation.",
    ["operation"],
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)
MODAL_BACKPRESSURE_REJECTIONS_TOTAL = Counter(
    "rag_modal_backpressure_rejections_total",
    "Modal requests rejected after the bounded admission wait by operation.",
    ["operation"],
    registry=REGISTRY,
)
NIM_GENERATION_DURATION_SECONDS = Histogram(
    "rag_nim_generation_duration_seconds",
    "NVIDIA NIM answer generation duration in seconds, including retry.",
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)
NIM_GENERATION_REQUESTS_TOTAL = Counter(
    "rag_nim_generation_requests_total",
    "NVIDIA NIM answer generations by outcome.",
    ["outcome"],
    registry=REGISTRY,
)
NIM_EMPTY_RESPONSES_TOTAL = Counter(
    "rag_nim_empty_responses_total",
    "Empty NVIDIA NIM responses by finish reason.",
    ["finish_reason"],
    registry=REGISTRY,
)
NIM_GENERATION_RETRIES_TOTAL = Counter(
    "rag_nim_generation_retries_total",
    "NVIDIA NIM answer generation retries.",
    registry=REGISTRY,
)
CACHE_REQUESTS_TOTAL = Counter(
    "rag_cache_requests_total",
    "Cache lookups by cache name and result.",
    ["cache", "result"],
    registry=REGISTRY,
)
AGENTIC_ANSWER_GENERATION_FAILED_TOTAL = Counter(
    "rag_agentic_answer_generation_failed_total",
    "Agentic runs that fell back to sources-only because generation failed.",
    registry=REGISTRY,
)
AGENTIC_REQUEST_DURATION_SECONDS = Histogram(
    "rag_agentic_request_duration_seconds",
    "End-to-end agentic RAG request duration in seconds.",
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)
AGENTIC_NODE_DURATION_SECONDS = Histogram(
    "rag_agentic_node_duration_seconds",
    "Agentic graph node duration in seconds by bounded node name.",
    ["node"],
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)
AGENTIC_DEADLINE_EXCEEDED_TOTAL = Counter(
    "rag_agentic_deadline_exceeded_total",
    "Agentic requests that exhausted their end-to-end deadline.",
    registry=REGISTRY,
)
MCP_TOOL_CALLS_TOTAL = Counter(
    "rag_mcp_tool_calls_total",
    "MCP tool calls by tool and status.",
    ["tool", "status"],
    registry=REGISTRY,
)
MCP_TOOL_DURATION_SECONDS = Histogram(
    "rag_mcp_tool_duration_seconds",
    "MCP tool execution duration in seconds by tool.",
    ["tool"],
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)
INGESTION_JOBS_TOTAL = Counter(
    "rag_ingestion_jobs_total",
    "Ingestion jobs by final status.",
    ["status"],
    registry=REGISTRY,
)
INGESTION_PAGES_TOTAL = Counter(
    "rag_ingestion_pages_total",
    "Ingested pages by per-page status.",
    ["status"],
    registry=REGISTRY,
)


def render_metrics() -> bytes:
    return generate_latest(REGISTRY)


__all__ = ["CONTENT_TYPE_LATEST", "REGISTRY", "render_metrics"]
