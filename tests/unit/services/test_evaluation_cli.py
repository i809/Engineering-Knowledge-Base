"""Live evaluation harness: observations, handler precedence, safe mutations."""

import asyncio
from types import SimpleNamespace

from src.services.evaluation.cli import LiveObservations, _merge_errors
from src.services.evaluation.runner import run_eval
from src.services.search.service import SearchResult

TASK = {"id": "R001", "interface": "search", "question": "q", "expect": {"min_hits": 1}}


def observation(hits=1):
    return {"hits": [{"content_url": "https://a", "source_domain": "cerebras.ai"}] * hits}


def observer(repo=None, manager=None, search=None):
    return LiveObservations(
        SimpleNamespace(),
        repo,
        search,
        SimpleNamespace(),
        SimpleNamespace(),
        manager=manager,
        top_k=3,
    )


def test_a_precomputed_observation_wins_over_the_builtin_search_call():
    calls = []

    def search(queries, top_k):
        calls.append(queries)
        return SimpleNamespace(hits=[], degraded=False, confidence="ok")

    results = run_eval(
        [TASK],
        search=search,
        handlers={"search": lambda task: observation()},
    )

    assert calls == []
    assert results[0]["status"] == "passed"


def test_agentic_task_carries_the_answer_generation_fallback_flag():
    class Agentic:
        graph_config = SimpleNamespace(guardrail_threshold=60)

        async def ask(self, question, user_id="eval", top_k=8):
            return {
                "query": question,
                "answer": "The LLM is unavailable right now. Sources that may help:\n- https://a",
                "sources": ["https://a"],
                "answer_generation_failed": True,
                "guardrail_score": 90,
                "hits": [{"content_url": "https://a", "chunk_text": "text"}],
                "retrieval_attempts": 1,
            }

    observer_ = LiveObservations(SimpleNamespace(), None, None, SimpleNamespace(), Agentic())

    result = asyncio.run(observer_.agentic_task({"question": "q"}))

    assert result["answer_generation_failed"] is True
    assert result["answer_kind"] == "grounded"


def test_ask_task_low_confidence_returns_no_answer_without_calling_the_llm():
    class Search:
        def search(self, queries, top_k):
            return SearchResult(
                hits=[{"content_url": "https://a"}], degraded=False, confidence="low"
            )

    class Nim:
        calls = 0

        async def generate_with_usage(self, *args, **kwargs):
            self.calls += 1
            raise AssertionError("low-confidence results must not reach the LLM")

    nim = Nim()
    observer_ = LiveObservations(SimpleNamespace(), None, Search(), nim, SimpleNamespace())

    result = asyncio.run(observer_.ask_task({"question": "q"}))

    assert result["answer_kind"] == "no_answer"
    assert result["answer"] == ""
    assert result["sources"] == []
    assert nim.calls == 0


def test_without_a_handler_a_missing_interface_is_skipped_not_failed():
    results = run_eval([dict(TASK, interface="mcp_search")], handlers={})

    assert results[0]["status"] == "skipped"
    assert "no handler" in results[0]["skip_reason"]


def test_an_observation_error_turns_the_result_into_a_failure():
    results = run_eval([TASK], handlers={"search": lambda task: observation()})

    _merge_errors(results, {"R001": "connection refused"})

    assert results[0]["status"] == "failed"
    assert "connection refused" in results[0]["failures"][0]


def test_source_add_deletes_a_source_it_created():
    class Repo:
        def __init__(self):
            self.sources = []
            self.deleted = []

        def list_sources(self):
            return self.sources

        def delete_source(self, domain):
            self.deleted.append(domain)
            return True

    class Manager:
        def add_by_url(self, url):
            return SimpleNamespace(queued=True)

    repo = Repo()
    result = asyncio.run(
        observer(repo=repo, manager=Manager()).source_add(
            {"payload": {"url": "https://www.cerebras.ai/blog/reap"}}
        )
    )

    assert result == {"queued": True, "created_source": True}
    assert repo.deleted == ["cerebras.ai"]


def test_source_add_keeps_an_existing_source_and_its_documents():
    class Repo:
        def list_sources(self):
            return [{"domain": "cerebras.ai"}]

        def delete_source(self, domain):
            raise AssertionError("must not delete an existing source")

    class Manager:
        def add_by_url(self, url):
            return SimpleNamespace(queued=False)

    result = asyncio.run(
        observer(repo=Repo(), manager=Manager()).source_add(
            {"payload": {"url": "https://www.cerebras.ai/blog/reap"}}
        )
    )

    assert result == {"queued": False, "created_source": False}


def test_source_toggle_restores_the_source_even_when_search_fails():
    class Repo:
        def __init__(self):
            self.calls = []

        def set_source_enabled(self, domain, enabled):
            self.calls.append((domain, enabled))
            return True

    class Search:
        def search(self, queries, top_k):
            raise RuntimeError("search down")

    repo = Repo()
    try:
        asyncio.run(
            observer(repo=repo, search=Search()).source_toggle(
                {"payload": {"domain": "deepmind.google"}, "question": "q"}
            )
        )
    except RuntimeError:
        pass

    assert repo.calls == [("deepmind.google", False), ("deepmind.google", True)]


def test_source_toggle_reports_whether_the_source_disappeared():
    class Repo:
        def set_source_enabled(self, domain, enabled):
            return True

    class Search:
        def search(self, queries, top_k):
            return SimpleNamespace(hits=[{"source_domain": "cerebras.ai"}], degraded=False,
                                   confidence="ok")

    result = asyncio.run(
        observer(repo=Repo(), search=Search()).source_toggle(
            {"payload": {"domain": "deepmind.google"}, "question": "q"}
        )
    )

    assert result == {"disabled_then_enabled": True, "gone_while_disabled": True}
