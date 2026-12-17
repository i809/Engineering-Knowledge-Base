"""Feedback survives in PostgreSQL even when tracing is down.

This is the real-database half of T062: the `/feedback` route and the Telegram
thumbs button both call these two repository methods.
"""

import pytest

pytestmark = pytest.mark.usefixtures("repo")


def test_a_rating_is_stored_with_the_question_answer_and_trace(repo):
    repo.add_feedback(
        score=0.0,
        trace_id="trace-9",
        comment="missed the point",
        question="How do I cut latency?",
        answer="Use wafer-scale memory. [1]",
        sources=["https://cerebras.ai/blog/a"],
        interface="telegram",
    )

    rows = repo.list_feedback()

    assert len(rows) == 1
    row = rows[0]
    assert row["score"] == 0.0
    assert row["trace_id"] == "trace-9"
    assert row["comment"] == "missed the point"
    assert row["question"] == "How do I cut latency?"
    assert row["answer"].startswith("Use wafer-scale memory")
    assert row["sources"] == ["https://cerebras.ai/blog/a"]
    assert row["interface"] == "telegram"
    assert row["created_at"] is not None


def test_negative_feedback_can_be_selected_for_the_evaluation_set(repo):
    repo.add_feedback(score=1.0, question="good one")
    repo.add_feedback(score=0.0, question="bad one")
    repo.add_feedback(score=-1.0, question="worse one")

    rows = repo.list_feedback(max_score=0.0)

    assert [row["question"] for row in rows] == ["worse one", "bad one"]


def test_feedback_is_listed_newest_first_and_bounded(repo):
    for index in range(3):
        repo.add_feedback(score=1.0, question=f"q{index}")

    rows = repo.list_feedback(limit=2)

    assert [row["question"] for row in rows] == ["q2", "q1"]
