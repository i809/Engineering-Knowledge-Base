"""AgenticRAGService: graph shape, result extraction, tracing and overrides.

The compiled graph is replaced by a fake, so no LLM or search runs here.
"""

import asyncio
import time
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage
from src.config import AgenticSettings, Settings
from src.observability.metrics import REGISTRY
from src.services.agents.agentic_rag import AgenticRAGService
from src.services.agents.config import GraphConfig
from src.services.agents.models import GuardrailScoring, SourceItem
from src.services.nvidia_nim.client import LLMResult
from src.services.search.service import QueryResult, SearchResult


class FakeSpan:
    def __init__(self):
        self.updates = []
        self.end_calls = 0

    def update(self, **kwargs):
        self.updates.append(kwargs)

    def end(self):
        self.end_calls += 1


class FakeTracer:
    def __init__(self):
        self.span = FakeSpan()
        self.flushed = 0
        self.trace_id = "trace-1"
        self.request = None
        self.client = object()  # truthy: tracing is enabled

    @contextmanager
    def trace_rag_request(self, **kwargs):
        self.request = kwargs
        yield self.span

    def get_trace_id(self):
        return self.trace_id

    def flush(self):
        self.flushed += 1


def service(tracer=None, graph_config=None):
    return AgenticRAGService(
        nvidia_nim_client=MagicMock(),
        search_service=MagicMock(),
        langfuse_tracer=tracer,
        graph_config=graph_config or GraphConfig(),
    )


def graph_result(**overrides):
    result = {
        "messages": [AIMessage(content="Wafer-scale memory cuts latency.")],
        "relevant_sources": [SourceItem(title="Scaling", url="https://cerebras.ai/blog/a")],
        "guardrail_result": GuardrailScoring(score=90, reason="engineering"),
        "sub_questions": ["How do I cut latency?"],
        "retrieval_attempts": 1,
        "grading_results": [],
        "relevant_hits": [],
    }
    result.update(overrides)
    return result


def fake_graph(svc, result):
    svc.graph.ainvoke = AsyncMock(return_value=result)
    return svc


def test_the_graph_has_the_scope_split_search_grade_retry_answer_flow():
    graph = service().graph.get_graph()

    assert {"guardrail", "split_questions", "search", "grade_documents", "rewrite_query", "generate_answer"} <= set(
        graph.nodes
    )


def test_graph_structure_is_a_string():
    assert isinstance(service().get_graph_structure(), str)


async def test_ask_returns_answer_sources_and_reasoning_steps():
    svc = fake_graph(service(), graph_result())

    result = await svc.ask("How do I cut latency?")

    assert result["answer"] == "Wafer-scale memory cuts latency."
    assert result["sources"] == ["https://cerebras.ai/blog/a"]
    assert result["retrieval_attempts"] == 1
    assert result["reasoning_steps"]  # non-empty, strings only
    assert all(isinstance(step, str) for step in result["reasoning_steps"])
    assert result["trace_id"] is None


async def test_the_requested_model_and_result_count_reach_the_graph():
    svc = fake_graph(service(), graph_result())

    await svc.ask("q", model="custom/model", top_k=5)

    context = svc.graph.ainvoke.call_args.kwargs["context"]
    assert context.model_name == "custom/model"
    assert context.top_k == 5


async def test_the_configured_defaults_are_used_without_overrides():
    svc = fake_graph(service(graph_config=GraphConfig(model="default/model", top_k=7)), graph_result())

    await svc.ask("q")

    context = svc.graph.ainvoke.call_args.kwargs["context"]
    assert context.model_name == "default/model"
    assert context.top_k == 7


async def test_empty_query_is_rejected_before_the_graph_runs():
    svc = fake_graph(service(), graph_result())

    with pytest.raises(ValueError, match="empty"):
        await svc.ask("   ")

    svc.graph.ainvoke.assert_not_called()


async def test_trace_id_and_span_output_are_recorded_when_tracing():
    tracer = FakeTracer()
    svc = fake_graph(service(tracer=tracer), graph_result())

    result = await svc.ask("q")

    assert result["trace_id"] == "trace-1"
    # the span context manager owns the end; the service must not end it again
    assert tracer.span.end_calls == 0
    assert tracer.span.updates[-1]["output"]["sources_count"] == 1
    assert tracer.flushed == 1


async def test_out_of_scope_answers_carry_no_sources():
    svc = fake_graph(
        service(),
        graph_result(
            messages=[AIMessage(content="I only cover engineering knowledge.")],
            relevant_sources=[],
            guardrail_result=GuardrailScoring(score=5, reason="cooking"),
        ),
    )

    result = await svc.ask("best pasta?")

    assert result["answer"] == "I only cover engineering knowledge."
    assert result["sources"] == []


async def test_no_result_answers_carry_no_sources():
    svc = fake_graph(
        service(),
        graph_result(
            messages=[AIMessage(content="I could not find a good source for that.")],
            relevant_sources=[],
        ),
    )

    result = await svc.ask("unknown topic")

    assert result["sources"] == []
    assert "could not find" in result["answer"]
    assert result["answer_generation_failed"] is False


async def test_sources_only_fallback_is_flagged_and_traced():
    tracer = FakeTracer()
    svc = fake_graph(
        service(tracer=tracer),
        graph_result(
            messages=[
                AIMessage(
                    content="The LLM is unavailable right now. Sources that may help:\n"
                    "- https://cerebras.ai/blog/a"
                )
            ],
            answer_generation_failed=True,
        ),
    )

    result = await svc.ask("How do I cut latency?")

    assert result["answer_generation_failed"] is True
    assert result["degraded"] is True
    assert tracer.span.updates[-1]["output"]["answer_generation_failed"] is True


def _metric(name, labels=None):
    return REGISTRY.get_sample_value(name, labels) or 0.0


class ScriptedNIM:
    def __init__(self):
        self.calls = 0

    async def generate_with_usage(self, prompt, **kwargs):
        self.calls += 1
        return LLMResult(text='{"score": 90, "reason": "engineering"}', model="test-model")


class SlowNIM:
    def __init__(self):
        self.calls = 0

    async def generate_with_usage(self, prompt, **kwargs):
        self.calls += 1
        await asyncio.sleep(1.0)
        return LLMResult(text="too late", model="test-model")


def real_graph_service(nim, agentic_settings=None):
    search = MagicMock()
    found = {
        "id": "c1",
        "chunk_text": "Wafer-scale memory cuts latency.",
        "title": "Scaling",
        "source_domain": "cerebras.ai",
        "content_url": "https://cerebras.ai/blog/a",
        "rerank_score": 0.9,
    }
    search.search.return_value = SearchResult(
        hits=[found],
        confidence="ok",
        groups=[QueryResult(query="q", hits=[found], confidence="ok")],
    )
    config = GraphConfig(settings=Settings(agentic=agentic_settings or AgenticSettings()))
    return AgenticRAGService(nim, search, graph_config=config)


async def test_the_real_graph_records_request_and_per_node_duration_metrics():
    nim = ScriptedNIM()
    svc = real_graph_service(nim)
    nodes = ("guardrail", "split_questions", "search", "grade_documents", "generate_answer")
    before_nodes = {
        node: _metric(
            "rag_agentic_node_duration_seconds_count", {"node": node}
        )
        for node in nodes
    }
    before_requests = _metric("rag_agentic_request_duration_seconds_count")
    before_deadline = _metric("rag_agentic_deadline_exceeded_total")

    result = await svc.ask("How do I cut latency?")

    assert result["answer_generation_failed"] is False
    assert result["degraded"] is False
    for node in nodes:
        assert (
            _metric("rag_agentic_node_duration_seconds_count", {"node": node})
            == before_nodes[node] + 1
        )
    assert _metric("rag_agentic_request_duration_seconds_count") == before_requests + 1
    assert _metric("rag_agentic_deadline_exceeded_total") == before_deadline


async def test_llm_latency_beyond_the_request_budget_returns_sources_only_quickly():
    nim = SlowNIM()
    svc = real_graph_service(nim, agentic_settings=AgenticSettings(timeout_seconds=0.05))
    before_deadline = _metric("rag_agentic_deadline_exceeded_total")
    before_failures = _metric("rag_agentic_answer_generation_failed_total")
    started = time.monotonic()

    result = await svc.ask("How do I cut latency?")

    assert time.monotonic() - started < 0.5
    assert nim.calls == 1  # the remaining nodes did not make more LLM calls
    assert result["answer_generation_failed"] is True
    assert result["degraded"] is True
    assert "timed out" in result["answer"].lower()
    assert _metric("rag_agentic_deadline_exceeded_total") == before_deadline + 1
    assert _metric("rag_agentic_answer_generation_failed_total") == before_failures + 1
