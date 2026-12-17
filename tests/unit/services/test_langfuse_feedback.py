"""Langfuse v3 feedback: scores are created with ``create_score``.

SDK 3.9 has no ``client.score``; the high-level method is
``create_score(*, name, value, trace_id, comment)``.
"""

from unittest.mock import MagicMock

from src.services.langfuse.client import LangfuseTracer


def tracer(client):
    t = LangfuseTracer.__new__(LangfuseTracer)  # no network, no settings needed
    t.settings = MagicMock()
    t.client = client
    return t


def test_feedback_is_created_as_a_score_on_the_trace():
    client = MagicMock()

    assert tracer(client).submit_feedback(trace_id="trace-1", score=1.0, comment="good") is True

    client.create_score.assert_called_once_with(
        trace_id="trace-1", name="user-feedback", value=1.0, comment="good"
    )


def test_a_failing_sdk_call_reports_failure_instead_of_raising():
    client = MagicMock()
    client.create_score.side_effect = RuntimeError("langfuse down")

    assert tracer(client).submit_feedback(trace_id="trace-1", score=0.0) is False


def test_feedback_without_a_client_is_skipped():
    assert tracer(None).submit_feedback(trace_id="trace-1", score=1.0) is False
