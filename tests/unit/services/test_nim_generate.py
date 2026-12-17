"""NIM generation: configured budget and a clear error when content is null.

Reasoning models (e.g. thinkingmachines/inkling-2-small) return
``content: null`` when the token budget is spent on reasoning tokens. That used
to explode inside pydantic validation; callers must get a controlled error.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from src.exceptions import LLMEmptyResponseError
from src.services.nvidia_nim.client import NVIDIANIMClient


def client(**overrides):
    return NVIDIANIMClient(base_url="http://127.0.0.1:9/v1", api_key="x", **overrides)


def response(content, finish_reason="stop"):
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])


def with_response(content, finish_reason="stop"):
    c = client()
    c.chat_completion = AsyncMock(return_value=response(content, finish_reason))
    return c


async def test_generate_returns_the_message_content():
    c = with_response("Use wafer-scale memory.")

    assert await c.generate("q") == "Use wafer-scale memory."


async def test_generate_without_an_override_uses_the_configured_budget():
    """The Telegram bot passes no cap, so the client's max_tokens is the budget."""
    c = with_response("answer")

    await c.generate("q")

    assert c.chat_completion.call_args.kwargs["max_tokens"] is None
    assert c._build_request([{"role": "user", "content": "q"}])["max_tokens"] == c.max_tokens


async def test_null_content_raises_a_controlled_error_with_the_reason():
    """A reasoning model that exhausted its budget must not look like a schema bug."""
    c = with_response(None, finish_reason="length")

    with pytest.raises(LLMEmptyResponseError) as excinfo:
        await c.generate("q", max_tokens=800)

    message = str(excinfo.value)
    assert "max_tokens=800" in message
    assert "reasoning" in message
    # finish_reason=length is deterministic at this budget: do not retry and pay twice.
    assert c.chat_completion.await_count == 1


async def test_blank_content_retries_once_and_then_raises():
    c = with_response("   \n")

    with pytest.raises(LLMEmptyResponseError):
        await c.generate("q")

    assert c.chat_completion.await_count == 2


async def test_a_transient_empty_response_recovers_on_the_bounded_retry():
    c = client()
    c.chat_completion = AsyncMock(
        side_effect=[response(None, finish_reason="stop"), response("Recovered.")]
    )

    assert await c.generate("q") == "Recovered."
    assert c.chat_completion.await_count == 2


async def test_empty_generation_metrics_track_length_without_retry():
    from src.observability.metrics import REGISTRY

    c = with_response(None, finish_reason="length")
    empty_before = (
        REGISTRY.get_sample_value(
            "rag_nim_empty_responses_total", {"finish_reason": "length"}
        )
        or 0.0
    )
    retries_before = (
        REGISTRY.get_sample_value("rag_nim_generation_retries_total") or 0.0
    )

    with pytest.raises(LLMEmptyResponseError):
        await c.generate("q", max_tokens=800)

    assert (
        REGISTRY.get_sample_value(
            "rag_nim_empty_responses_total", {"finish_reason": "length"}
        )
        or 0.0
    ) == empty_before + 1
    assert (
        REGISTRY.get_sample_value("rag_nim_generation_retries_total") or 0.0
    ) == retries_before


async def test_empty_generation_metrics_track_the_bounded_retry():
    from src.observability.metrics import REGISTRY

    c = with_response("   \n")
    empty_before = (
        REGISTRY.get_sample_value(
            "rag_nim_empty_responses_total", {"finish_reason": "stop"}
        )
        or 0.0
    )
    retries_before = (
        REGISTRY.get_sample_value("rag_nim_generation_retries_total") or 0.0
    )

    with pytest.raises(LLMEmptyResponseError):
        await c.generate("q")

    assert (
        REGISTRY.get_sample_value(
            "rag_nim_empty_responses_total", {"finish_reason": "stop"}
        )
        or 0.0
    ) == empty_before + 2
    assert (
        REGISTRY.get_sample_value("rag_nim_generation_retries_total") or 0.0
    ) == retries_before + 1
