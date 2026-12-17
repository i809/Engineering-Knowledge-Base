"""Behaviour of SearchService.search(): the one search path shared by all interfaces."""

from src.services.modal_models.client import ModalBusyError, ModalUnavailableError
from src.services.search.service import SearchService


class FakeRepo:
    def __init__(self):
        self.bm25_hits = [{"id": "a", "chunk_text": "alpha", "source_domain": "x.com"}]
        self.hybrid_hits = [{"id": "h", "chunk_text": "hybrid", "source_domain": "x.com"}]
        self.calls = []
        self.hybrid_top_k = None

    def search_bm25(self, query, top_k=10, source_domain=None, content_type=None):
        self.calls.append("bm25")
        return list(self.bm25_hits)

    def search_hybrid(self, query, query_embedding, top_k=10, source_domain=None,
                      content_type=None, rrf_k=60.0):
        self.calls.append("hybrid")
        self.hybrid_top_k = top_k
        return list(self.hybrid_hits)


class FakeEmbeddings:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def embed_query(self, query):
        self.calls += 1
        if self.fail:
            raise ModalUnavailableError("cold start timeout")
        return [0.0] * 4

    def embed_queries(self, queries):
        self.calls += 1
        if self.fail:
            raise ModalUnavailableError("cold start timeout")
        return [[0.0] * 4 for _ in queries]


def make_service(repo=None, embeddings=None, **kw):
    return SearchService(
        repo=repo or FakeRepo(),
        embeddings=embeddings or FakeEmbeddings(),
        reranker=kw.pop("reranker", None),
        **kw,
    )


def test_modal_down_returns_bm25_results_marked_degraded():
    from src.observability.metrics import REGISTRY

    before = (
        REGISTRY.get_sample_value(
            "rag_search_requests_total",
            {"degraded": "true", "confidence": "unknown"},
        )
        or 0.0
    )
    repo = FakeRepo()
    service = make_service(repo=repo, embeddings=FakeEmbeddings(fail=True))

    result = service.search(["how to scale a knowledge base"])

    assert [h["id"] for h in result.hits] == ["a"]
    assert result.degraded is True
    assert result.confidence == "unknown"
    assert repo.calls == ["bm25"]
    assert (
        REGISTRY.get_sample_value(
            "rag_search_requests_total",
            {"degraded": "true", "confidence": "unknown"},
        )
        or 0.0
    ) == before + 1


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_after_a_failure_modal_is_skipped_during_cooldown():
    embeddings = FakeEmbeddings(fail=True)
    clock = Clock()
    service = make_service(embeddings=embeddings, cooldown_seconds=30, clock=clock)

    service.search(["q1"])
    clock.now += 5
    second = service.search(["q2"])

    assert embeddings.calls == 1  # second search did not wait on Modal
    assert second.degraded is True


def test_modal_is_retried_after_the_cooldown_expires():
    embeddings = FakeEmbeddings(fail=True)
    clock = Clock()
    service = make_service(embeddings=embeddings, cooldown_seconds=30, clock=clock)

    service.search(["q1"])
    clock.now += 31
    embeddings.fail = False
    result = service.search(["q2"])

    assert embeddings.calls == 2
    assert result.degraded is False


class Timer:
    """One second per call, so embed + rerank measure exactly two seconds."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 1.0
        return self.now


def test_search_reports_the_measured_modal_time_and_cost():
    service = make_service(
        reranker=FakeReranker([0.9]),
        timer=Timer(),
        modal_cost_per_second=0.5,
    )

    result = service.search(["how to scale"])

    assert result.modal_seconds == 2.0
    assert result.modal_cost_usd == 1.0


def test_bm25_only_search_costs_nothing_when_modal_is_skipped():
    embeddings = FakeEmbeddings(fail=True)
    clock = Clock()
    service = make_service(embeddings=embeddings, cooldown_seconds=30, clock=clock,
                           timer=Timer(), modal_cost_per_second=0.5)

    service.search(["q1"])  # fails once and starts the cooldown
    result = service.search(["q2"])

    assert result.degraded is True
    assert result.modal_seconds == 0.0
    assert result.modal_cost_usd == 0.0


class FakeReranker:
    def __init__(self, scores=None, fail=False):
        self.scores, self.fail = scores, fail
        self.calls = []

    def rerank(self, query, documents):
        self.calls.append((query, documents))
        if self.fail:
            raise ModalUnavailableError("rerank down")
        return self.scores

    def rerank_batch(self, queries, documents):
        self.calls.append((queries, documents))
        if self.fail:
            raise ModalUnavailableError("rerank down")
        return [self.scores for _ in queries]


def three_hits():
    repo = FakeRepo()
    repo.hybrid_hits = [
        {"id": "first", "chunk_text": "t1", "source_domain": "x.com"},
        {"id": "second", "chunk_text": "t2", "source_domain": "x.com"},
        {"id": "third", "chunk_text": "t3", "source_domain": "x.com"},
    ]
    return repo


def test_rerank_scores_reorder_hits_and_attach_scores():
    service = make_service(repo=three_hits(), reranker=FakeReranker([0.1, 0.9, 0.5]))

    result = service.search(["q"])

    assert [h["id"] for h in result.hits] == ["second", "third", "first"]
    assert result.hits[0]["rerank_score"] == 0.9
    assert result.degraded is False
    assert result.confidence == "ok"


def test_all_weak_rerank_scores_flag_low_confidence():
    service = make_service(
        repo=three_hits(), reranker=FakeReranker([0.05, 0.1, 0.02]),
        low_confidence_threshold=0.3,
    )

    assert service.search(["q"]).confidence == "low"


def test_reranker_failure_keeps_rrf_order_and_marks_degraded():
    service = make_service(repo=three_hits(), reranker=FakeReranker(fail=True))

    result = service.search(["q"])

    assert [h["id"] for h in result.hits] == ["first", "second", "third"]
    assert result.degraded is True
    assert result.confidence == "unknown"


def test_reranker_sees_a_wide_candidate_pool_and_results_are_trimmed_to_top_k():
    repo = FakeRepo()
    repo.hybrid_hits = [
        {"id": name, "chunk_text": name, "source_domain": "x.com"}
        for name in ("first", "second", "third", "fourth")
    ]
    service = make_service(repo=repo, reranker=FakeReranker([0.1, 0.8, 0.3, 0.9]))

    result = service.search(["q"], top_k=2)

    assert repo.hybrid_top_k == 20  # rerank candidates, not just the 2 requested
    assert [h["id"] for h in result.hits] == ["fourth", "second"]


def test_degraded_rrf_order_is_also_trimmed_to_top_k():
    service = make_service(repo=three_hits(), reranker=FakeReranker(fail=True))

    result = service.search(["q"], top_k=2)

    assert [h["id"] for h in result.hits] == ["first", "second"]
    assert result.degraded is True


class QueryRepo:
    """Returns different hits per query, like a real hybrid search would."""

    def __init__(self, hits_by_query):
        self.hits_by_query = hits_by_query
        self.hybrid_top_k = None
        self.queries = []

    def search_bm25(self, query, top_k=10, source_domain=None, content_type=None):
        self.queries.append(query)
        return list(self.hits_by_query.get(query, []))

    def search_hybrid(self, query, query_embedding, top_k=10, source_domain=None,
                      content_type=None, rrf_k=60.0):
        self.queries.append(query)
        self.hybrid_top_k = top_k
        return list(self.hits_by_query.get(query, []))


class QueryReranker:
    def __init__(self, scores_by_query):
        self.scores_by_query = scores_by_query
        self.batch_calls = 0

    def rerank(self, query, documents):
        return self.scores_by_query[query]

    def rerank_batch(self, queries, documents):
        self.batch_calls += 1
        return [self.scores_by_query[query] for query in queries]


def test_multi_query_search_balances_companies_and_keeps_each_group():
    repo = QueryRepo({
        "q1": [{"id": f"a{i}", "chunk_text": f"a{i}", "source_domain": "a.com"} for i in range(5)],
        "q2": [{"id": f"b{i}", "chunk_text": f"b{i}", "source_domain": "b.com"} for i in range(5)],
    })
    service = make_service(
        repo=repo,
        reranker=QueryReranker({"q1": [0.9 - i / 100 for i in range(5)],
                                "q2": [0.8 - i / 100 for i in range(5)]}),
    )

    result = service.search(["q1", "q2"], top_k=5)

    assert repo.hybrid_top_k == 20
    assert [h["id"] for h in result.hits] == ["a0", "b0", "a1", "b1", "a2", "b2"]
    assert [group.query for group in result.groups] == ["q1", "q2"]
    assert [len(group.hits) for group in result.groups] == [3, 3]
    assert result.confidence == "ok"


def test_multi_query_search_drops_weak_groups_instead_of_padding():
    repo = QueryRepo({
        "q1": [{"id": "a0", "chunk_text": "a0", "source_domain": "a.com"}],
        "q2": [{"id": "b0", "chunk_text": "b0", "source_domain": "b.com"}],
    })
    service = make_service(
        repo=repo,
        reranker=QueryReranker({"q1": [0.9], "q2": [0.1]}),
        low_confidence_threshold=0.3,
    )

    result = service.search(["q1", "q2"], top_k=5)

    assert [h["id"] for h in result.hits] == ["a0"]
    assert result.confidence == "low"
    assert [group.confidence for group in result.groups] == ["ok", "low"]


def test_multi_query_embeds_and_reranks_in_one_batch():
    repo = QueryRepo({
        "q1": [{"id": "a0", "chunk_text": "a0", "source_domain": "a.com"}],
        "q2": [{"id": "b0", "chunk_text": "b0", "source_domain": "b.com"}],
    })
    embeddings = FakeEmbeddings()
    reranker = QueryReranker({"q1": [0.9], "q2": [0.8]})
    service = make_service(repo=repo, embeddings=embeddings, reranker=reranker)

    result = service.search(["q1", "q2"], top_k=5)

    assert embeddings.calls == 1
    assert reranker.batch_calls == 1
    assert [h["rerank_score"] for h in result.hits] == [0.9, 0.8]


def test_batch_reranker_failure_marks_all_groups_degraded_and_keeps_rrf_order():
    repo = QueryRepo({
        "q1": [{"id": "a0", "chunk_text": "a0", "source_domain": "a.com"}],
        "q2": [{"id": "b0", "chunk_text": "b0", "source_domain": "b.com"}],
    })
    service = make_service(
        repo=repo, embeddings=FakeEmbeddings(), reranker=FakeReranker(fail=True)
    )

    result = service.search(["q1", "q2"], top_k=5)

    assert result.degraded is True
    assert result.confidence == "unknown"
    assert [h["id"] for h in result.hits] == ["a0", "b0"]
    assert [group.degraded for group in result.groups] == [True, True]


def test_batch_rerank_skips_questions_with_no_hits():
    repo = QueryRepo({"q1": [{"id": "a0", "chunk_text": "a0", "source_domain": "a.com"}]})
    reranker = FakeReranker([0.9])
    service = make_service(repo=repo, embeddings=FakeEmbeddings(), reranker=reranker)

    result = service.search(["q1", "q2"], top_k=5)

    assert reranker.calls == [(["q1"], [["a0"]])]
    assert [h["id"] for h in result.hits] == ["a0"]
    assert [group.confidence for group in result.groups] == ["ok", "unknown"]


def test_modal_busy_degrades_only_the_current_search_without_cooldown():
    class BusyThenFineEmbeddings(FakeEmbeddings):
        def embed_query(self, query):
            self.calls += 1
            if self.calls == 1:
                raise ModalBusyError("all Modal slots busy")
            return [0.0] * 4

    embeddings = BusyThenFineEmbeddings()
    clock = Clock()
    service = make_service(embeddings=embeddings, cooldown_seconds=30, clock=clock)

    first = service.search(["q1"])
    second = service.search(["q2"])

    assert first.degraded is True
    assert embeddings.calls == 2
    assert second.degraded is False


def test_low_confidence_no_answer_rule_only_refuses_non_degraded_low():
    from src.services.search.service import SearchResult, is_low_confidence_no_answer

    assert is_low_confidence_no_answer(
        SearchResult(hits=[{"id": "x"}], degraded=False, confidence="low")
    )
    assert not is_low_confidence_no_answer(
        SearchResult(hits=[{"id": "x"}], degraded=True, confidence="low")
    )
    assert not is_low_confidence_no_answer(
        SearchResult(hits=[{"id": "x"}], degraded=True, confidence="unknown")
    )
    assert not is_low_confidence_no_answer(
        SearchResult(hits=[{"id": "x"}], degraded=False, confidence="ok")
    )
