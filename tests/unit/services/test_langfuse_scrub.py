"""Langfuse payloads never carry credentials."""

from unittest.mock import MagicMock

from src.services.langfuse.client import LangfuseTracer, scrub


def test_secret_named_keys_are_replaced_at_any_depth():
    payload = {
        "query": "how does it work",
        "api_key": "abc",
        "nested": [{"password": "hunter2", "authorization": "Bearer abc"}],
    }

    cleaned = scrub(payload)

    assert cleaned["query"] == "how does it work"
    assert cleaned["api_key"] == "[redacted]"
    assert cleaned["nested"][0]["password"] == "[redacted]"
    assert cleaned["nested"][0]["authorization"] == "[redacted]"


def test_secret_looking_values_are_replaced_inside_text():
    cleaned = scrub("key sk-live-abcdefghij and nvapi-123456789 and Bearer tok123456")

    assert "sk-live-abcdefghij" not in cleaned
    assert "nvapi-123456789" not in cleaned
    assert "tok123456" not in cleaned
    assert cleaned.count("[redacted]") == 3


def test_ordinary_text_and_numbers_pass_through():
    payload = {"query": "Cerebras serves GPT-5.6 at 750 tokens/s", "top_k": 8, "hits": [1, 2]}

    assert scrub(payload) == payload


def test_update_span_scrubs_output_and_metadata():
    tracer = LangfuseTracer.__new__(LangfuseTracer)
    tracer.client = MagicMock()
    span = MagicMock()

    tracer.update_span(
        span,
        output={"answer": "use sk-live-abcdefghij", "api_key": "abc"},
        metadata={"Authorization": "Bearer abcdefghij", "latency_ms": 12.0},
    )

    kwargs = span.update.call_args.kwargs
    assert "sk-live-abcdefghij" not in str(kwargs)
    assert kwargs["output"]["api_key"] == "[redacted]"
    assert kwargs["metadata"]["Authorization"] == "[redacted]"
    assert kwargs["metadata"]["latency_ms"] == 12.0
    span.end.assert_called_once()
