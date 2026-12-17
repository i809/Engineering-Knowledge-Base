"""Negative feedback is only a candidate: export renders tasks, never rewrites ratings."""

import yaml
from src.services.evaluation.feedback import (
    append_tasks,
    render_tasks_yaml,
    tasks_from_feedback,
)


def row(**kw):
    base = {
        "score": 0.0,
        "question": "How do I cut latency?",
        "answer": "Use wafer-scale memory.",
        "sources": ["https://cerebras.ai/blog/a"],
        "interface": "telegram",
        "comment": "wrong product",
        "created_at": "2026-12-13 10:00:00+00:00",
    }
    base.update(kw)
    return base


def test_a_rated_down_answer_becomes_a_capability_task():
    tasks = tasks_from_feedback([row()])

    assert len(tasks) == 1
    task = tasks[0]
    assert task["id"] == "FB001"
    assert task["set"] == "capability"
    assert task["category"] == "feedback"
    assert task["interface"] == "agentic_ask"
    assert task["question"] == "How do I cut latency?"
    assert task["expect"] == {"min_hits": 1}
    assert "rated 0.0 in telegram" in task["failure"]
    assert "wrong product" in task["failure"]


def test_rows_without_a_question_are_skipped_and_ids_stay_sequential():
    tasks = tasks_from_feedback([row(question=None), row(question="second"), row(question="third")])

    assert [task["id"] for task in tasks] == ["FB001", "FB002"]
    assert [task["question"] for task in tasks] == ["second", "third"]


def test_the_start_offset_keeps_existing_ids_free():
    assert tasks_from_feedback([row()], start=27)[0]["id"] == "FB027"


def test_rendering_is_valid_yaml_with_every_candidate():
    tasks = tasks_from_feedback([row(), row(question="second")])

    parsed = yaml.safe_load(render_tasks_yaml(tasks))

    assert [task["question"] for task in parsed] == ["How do I cut latency?", "second"]


def test_append_keeps_the_existing_file_valid_and_adds_under_tasks(tmp_path):
    path = tmp_path / "tasks.yaml"
    path.write_text(
        "# keep this comment\n"
        "version: 1\n"
        "tasks:\n"
        "  - id: R001\n"
        "    question: existing\n"
    )

    append_tasks(path, tasks_from_feedback([row()]))

    text = path.read_text()
    assert "# keep this comment" in text
    parsed = yaml.safe_load(text)
    assert [task["id"] for task in parsed["tasks"]] == ["R001", "FB001"]


def test_append_with_nothing_to_add_leaves_the_file_untouched(tmp_path):
    path = tmp_path / "tasks.yaml"
    path.write_text("version: 1\ntasks: []\n")

    append_tasks(path, [])

    assert path.read_text() == "version: 1\ntasks: []\n"
