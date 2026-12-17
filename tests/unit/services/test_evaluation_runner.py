"""Evaluation runner: metrics, expectation checks, skips and set separation."""

from types import SimpleNamespace

from src.services.evaluation.runner import (
    citation_validity,
    evaluate_task,
    load_tasks,
    ndcg_at_k,
    recall_at_k,
    run_eval,
    summarize,
)

TASKS = "tests/eval/tasks.yaml"


def hit(url, company="cerebras.ai"):
    return {"content_url": url, "source_domain": company}


def test_the_seed_set_is_valid_and_has_both_sets():
    data = load_tasks(TASKS)

    assert 20 <= len(data["tasks"]) <= 50
    assert {task.get("set", "regression") for task in data["tasks"]} == {
        "regression",
        "capability",
    }
    assert len(load_tasks(TASKS, "regression")["tasks"]) < len(data["tasks"])


def test_recall_at_50_counts_graded_urls_found():
    relevance = {"https://a": 3, "https://b": 2, "https://c": 1}

    assert recall_at_k([hit("https://a"), hit("https://b")], relevance) == 2 / 3
    assert recall_at_k([hit("https://z")], relevance) == 0.0


def test_ndcg_at_8_rewards_the_ideal_order():
    relevance = {"https://a": 3, "https://b": 2, "https://c": 1}

    assert ndcg_at_k(
        [hit("https://a"), hit("https://b"), hit("https://c")], relevance
    ) == 1.0
    reversed_score = ndcg_at_k(
        [hit("https://c"), hit("https://b"), hit("https://a")], relevance
    )
    assert 0.0 < reversed_score < 1.0


def test_ndcg_grades_each_url_once_however_many_chunks_it_has():
    hits = [hit("https://a"), hit("https://a"), hit("https://a"), hit("https://b")]

    score = ndcg_at_k(hits, {"https://a": 3, "https://b": 2})

    assert score == 1.0


def test_citation_validity_checks_numbers_and_stored_urls():
    sources = [{"url": "https://a"}, {"url": "https://b"}]

    assert citation_validity("A [1] and B [2].", sources)
    assert not citation_validity("A [3].", sources)
    assert not citation_validity("A [1].", [{"url": ""}])
    assert not citation_validity("A [1].", [{"url": "https://other"}], {"https://a"})


def test_evaluate_task_checks_balancing_expectations():
    task = {
        "id": "T1",
        "expect": {
            "companies": ["a.com"],
            "max_per_company": 2,
            "max_total": 3,
        },
        "relevance": {"https://a.com/1": 3},
    }
    observation = {
        "hits": [hit("https://a.com/1", "a.com"), hit("https://a.com/2", "a.com"),
                 hit("https://a.com/3", "a.com")]
    }

    result = evaluate_task(task, observation)

    assert result["status"] == "failed"
    assert any("company count" in failure for failure in result["failures"])
    assert result["metrics"]["recall_at_50"] == 1.0


def test_evaluate_task_checks_answers_and_actions():
    answer_task = {
        "id": "A1",
        "expect": {"answer_kind": "no_answer", "answer_contains": ["not found"]},
    }
    assert evaluate_task(
        answer_task, {"answer": "I have not found this.", "answer_kind": "no_answer"}
    )["status"] == "passed"

    action_task = {"id": "S1", "expect": {"refused": True, "status": 403}}
    assert evaluate_task(action_task, {"refused": False, "status": 403})["status"] == "failed"


def test_sources_only_fallback_fails_even_when_the_expected_kind_matches():
    task = {"id": "C1", "expect": {"answer_kind": "grounded"}}
    observation = {
        "answer": "The LLM is unavailable right now. Sources that may help:\n- https://a",
        "answer_kind": "grounded",
        "sources": [{"url": "https://a"}],
        "hits": [hit("https://a")],
        "answer_generation_failed": True,
    }

    result = evaluate_task(task, observation)

    assert result["status"] == "failed"
    assert any("answer generation failed" in failure for failure in result["failures"])


def test_run_eval_skips_unmet_requirements_and_missing_handlers():
    tasks = [
        {"id": "R", "interface": "search", "question": "q", "expect": {"min_hits": 0}},
        {"id": "C", "set": "capability", "question": "q", "requires": {"min_sources": 3},
         "expect": {}},
        {"id": "M", "interface": "source_add", "payload": {"url": "x"},
         "requires": {"confirm": True}, "expect": {}},
        {"id": "X", "interface": "mcp_search", "queries": ["q"], "expect": {}},
    ]
    search = lambda queries, top_k: SimpleNamespace(hits=[hit("https://a")], degraded=False,
                                                    confidence="ok")

    results = run_eval(tasks, search=search, source_count=2)

    assert [result["status"] for result in results] == ["passed", "skipped", "skipped", "skipped"]
    assert "3 sources" in results[1]["skip_reason"]
    assert "allow_mutations" in results[2]["skip_reason"]
    assert "no handler" in results[3]["skip_reason"]


def test_run_eval_uses_handlers_and_summarizes_sets():
    tasks = [
        {"id": "A", "interface": "ask", "question": "q",
         "expect": {"answer_kind": "grounded"}, "relevance": {"https://a": 3}},
    ]

    results = run_eval(
        tasks,
        handlers={"ask": lambda task: {"answer": "yes [1]", "sources": [{"url": "https://a"}],
                                       "answer_kind": "grounded", "hits": [hit("https://a")]}},
    )

    assert results[0]["status"] == "passed"
    summary = summarize(results)
    assert summary["by_status"]["passed"] == 1
    assert summary["metrics"]["recall_at_50"] == 1.0
