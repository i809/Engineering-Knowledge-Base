"""Tracing records latency, Modal cost, model and prompt version, tokens and errors."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from src.services.agents.nodes.utils import generate_traced
from src.services.langfuse.tracer import RAGTracer
from src.services.nvidia_nim.client import LLMResult


class FakeLangfuseTracer:
    def __init__(self):
        self.span_updates = []
        self.generation_updates = []
        self.created = []

    def create_span(self, trace, name, input_data=None, metadata=None):
        span = SimpleNamespace(name=name, input=input_data)
        self.created.append(span)
        return span

    def create_generation(self, trace, name, model, input_data=None, prompt_version=None, metadata=None):
        generation = SimpleNamespace(name=name, model=model, version=prompt_version)
        self.created.append(generation)
        return generation

    def update_span(self, span, output=None, metadata=None, level=None, status_message=None):
        self.span_updates.append(
            {"span": span, "output": output, "metadata": metadata,
             "level": level, "status_message": status_message}
        )

    def update_generation(self, generation, output, usage_metadata=None, metadata=None,
                          level=None, status_message=None):
        self.generation_updates.append(
            {"generation": generation, "output": output, "usage": usage_metadata,
             "metadata": metadata, "level": level}
        )


def test_end_search_records_latency_degradation_and_modal_cost():
    tracer = FakeLangfuseTracer()
    result = SimpleNamespace(degraded=False, confidence="ok", modal_seconds=1.25, modal_cost_usd=0.000383)

    RAGTracer(tracer).end_search(
        object(), [{"chunk_text": "a"}], ["https://a"], 1, latency_ms=1300.0, result=result
    )

    update = tracer.span_updates[0]
    assert update["metadata"] == {
        "latency_ms": 1300.0,
        "modal_seconds": 1.25,
        "modal_cost_usd": 0.000383,
    }
    assert update["output"]["degraded"] is False
    assert update["output"]["confidence"] == "ok"


def test_generate_traced_records_model_prompt_version_and_tokens():
    nim = SimpleNamespace(
        generate_with_usage=AsyncMock(
            return_value=LLMResult(
                text="answer", model="test-model", prompt_tokens=10,
                completion_tokens=5, total_tokens=15,
            )
        )
    )
    tracer = FakeLangfuseTracer()
    runtime = SimpleNamespace(
        context=SimpleNamespace(
            langfuse_enabled=True,
            langfuse_tracer=tracer,
            trace=object(),
            model_name="test-model",
            nvidia_nim_client=nim,
        )
    )

    answer = asyncio.run(
        generate_traced(runtime, operation="guardrail", prompt="p", prompt_version="guardrail-v1")
    )

    assert answer == "answer"
    generation = tracer.created[0]
    assert generation.model == "test-model"
    assert generation.version == "guardrail-v1"
    update = tracer.generation_updates[0]
    assert update["usage"]["total_tokens"] == 15
    assert update["metadata"]["prompt_version"] == "guardrail-v1"


def test_generate_traced_marks_the_span_on_failure_and_reraises():
    nim = SimpleNamespace(generate_with_usage=AsyncMock(side_effect=RuntimeError("LLM down")))
    tracer = FakeLangfuseTracer()
    runtime = SimpleNamespace(
        context=SimpleNamespace(
            langfuse_enabled=True,
            langfuse_tracer=tracer,
            trace=object(),
            model_name="test-model",
            nvidia_nim_client=nim,
        )
    )

    try:
        with pytest.raises(RuntimeError, match="LLM down"):
            asyncio.run(
                generate_traced(runtime, operation="split_questions", prompt="p", prompt_version="split-v1")
            )
    finally:
        update = tracer.generation_updates[0]
        assert update["level"] == "ERROR"
        assert update["output"]["error"] == "LLM down"
