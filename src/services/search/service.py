"""Shared search service used by the API, Telegram and MCP."""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from src.observability.metrics import SEARCH_DURATION_SECONDS, SEARCH_REQUESTS_TOTAL
from src.services.modal_models.client import ModalBusyError, ModalUnavailableError
from src.services.search.balance import balance, companies_named_in

logger = logging.getLogger(__name__)


@dataclass
class QueryResult:
    query: str
    hits: List[Dict[str, Any]] = field(default_factory=list)
    degraded: bool = False
    confidence: str = "unknown"
    modal_seconds: float = 0.0
    modal_cost_usd: float = 0.0


@dataclass
class SearchResult:
    hits: List[Dict[str, Any]] = field(default_factory=list)
    degraded: bool = False
    confidence: str = "unknown"
    groups: List[QueryResult] = field(default_factory=list)
    modal_seconds: float = 0.0
    modal_cost_usd: float = 0.0


NO_RELIABLE_ANSWER_TEXT = (
    "I couldn't find a reliable answer in the knowledge base for that question."
)


def is_low_confidence_no_answer(result: SearchResult) -> bool:
    """A successful hybrid search with only weak matches must not be answered.

    Degraded BM25 results carry confidence "unknown" and are still answered so the
    user gets the keyword hits and the degradation notice.
    """
    return not result.degraded and result.confidence == "low"


class SearchService:
    """Hybrid search. BM25-only results come back only when Modal is really down.

    A cold container is not "down": the query waits for it to boot and gets the full
    hybrid answer. Only a failure (unreachable, stopped, rejected, or no answer within
    the cold-start budget) degrades to BM25, and then Modal is skipped for
    `cooldown_seconds` so the next searches are not each made to wait out the budget.
    """

    def __init__(
        self,
        repo,
        embeddings,
        reranker: Optional[Any] = None,
        cooldown_seconds: float = 30.0,
        low_confidence_threshold: float = 0.3,
        rrf_candidates: int = 20,
        max_per_company: int = 3,
        min_per_question: int = 2,
        max_total: int = 12,
        modal_cost_per_second: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        timer: Callable[[], float] = time.perf_counter,
    ):
        self._repo = repo
        self._embeddings = embeddings
        self._reranker = reranker
        self._cooldown = cooldown_seconds
        self._low_threshold = low_confidence_threshold
        self._candidates = rrf_candidates
        self._max_per_company = max_per_company
        self._min_per_question = min_per_question
        self._max_total = max_total
        self._modal_cost_per_second = modal_cost_per_second
        self._clock = clock
        self._timer = timer
        self._skip_modal_until = 0.0

    def search(self, queries: List[str], top_k: int = 10,
               source_domain: Optional[str] = None) -> SearchResult:
        """Search one question as top-k, or several as one balanced result.

        Several sub-questions keep at least two hits each where relevant, never
        exceed the per-company and total caps, and are returned once (deduped).
        A single question keeps the plain top-k behaviour of the API.
        """
        cleaned = [query.strip() for query in queries if query and query.strip()]
        started = time.perf_counter()
        if len(cleaned) <= 1:
            question = cleaned[0] if cleaned else (queries[0] if queries else "")
            result = self._as_result(self._search_query(question, top_k, source_domain))
        else:
            result = self._search_many(cleaned, top_k, source_domain)
        SEARCH_REQUESTS_TOTAL.labels(
            degraded=str(result.degraded).lower(), confidence=result.confidence
        ).inc()
        SEARCH_DURATION_SECONDS.observe(time.perf_counter() - started)
        return result

    def _search_many(
        self, questions: List[str], top_k: int, source_domain: Optional[str]
    ) -> SearchResult:
        """Search sub-questions with one embedding batch and one rerank batch."""
        pool = max(self._candidates, top_k)
        vectors, modal_seconds = self._embed_many(questions)
        if vectors is None:
            groups = [
                QueryResult(
                    query=question,
                    hits=self._repo.search_bm25(
                        question, top_k=pool, source_domain=source_domain
                    ),
                    degraded=True,
                    confidence="unknown",
                )
                for question in questions
            ]
        else:
            hit_lists = [
                self._repo.search_hybrid(
                    question, vector, top_k=pool, source_domain=source_domain
                )
                for question, vector in zip(questions, vectors)
            ]
            groups, rerank_seconds = self._rerank_many(questions, hit_lists)
            modal_seconds += rerank_seconds

        named = {source_domain} if source_domain else companies_named_in(
            questions, [group.hits for group in groups]
        )
        hits, per_group = balance(
            [group.hits for group in groups],
            named_companies=named,
            max_per_company=self._max_per_company,
            min_per_group=self._min_per_question,
            max_total=self._max_total,
            relevance_threshold=self._low_threshold,
        )
        for group, selected in zip(groups, per_group):
            group.hits = selected

        confidences = {group.confidence for group in groups}
        if "low" in confidences:
            confidence = "low"
        elif "ok" in confidences:
            confidence = "ok"
        else:
            confidence = "unknown"
        return SearchResult(
            hits=hits,
            degraded=any(group.degraded for group in groups),
            confidence=confidence,
            groups=groups,
            modal_seconds=round(modal_seconds, 4),
            modal_cost_usd=self._cost(modal_seconds),
        )

    def _as_result(self, query_result: QueryResult) -> SearchResult:
        return SearchResult(
            hits=query_result.hits,
            degraded=query_result.degraded,
            confidence=query_result.confidence,
            groups=[query_result],
            modal_seconds=query_result.modal_seconds,
            modal_cost_usd=query_result.modal_cost_usd,
        )

    def _cost(self, seconds: float) -> float:
        return round(seconds * self._modal_cost_per_second, 6)

    def _search_query(self, query: str, top_k: int,
                      source_domain: Optional[str]) -> QueryResult:
        vector, modal_seconds = self._embed(query)
        if vector is None:
            hits = self._repo.search_bm25(query, top_k=top_k, source_domain=source_domain)
            return QueryResult(
                hits=hits,
                query=query,
                degraded=True,
                confidence="unknown",
                modal_seconds=round(modal_seconds, 4),
                modal_cost_usd=self._cost(modal_seconds),
            )
        # Fetch a wide RRF pool for the reranker, then trim to what the caller asked for
        pool = max(self._candidates, top_k)
        hits = self._repo.search_hybrid(query, vector, top_k=pool, source_domain=source_domain)
        result = self._rerank(query, hits, modal_seconds)
        result.hits = result.hits[:top_k]
        return result

    def _rerank(self, query: str, hits: List[Dict[str, Any]],
                modal_seconds: float = 0.0) -> QueryResult:
        if self._reranker is None or not hits:
            return QueryResult(
                hits=hits,
                query=query,
                confidence="unknown",
                modal_seconds=round(modal_seconds, 4),
                modal_cost_usd=self._cost(modal_seconds),
            )
        started = self._timer()
        try:
            scores = self._reranker.rerank(query, [h["chunk_text"] for h in hits])
        except ModalUnavailableError as exc:
            logger.warning("Reranker unavailable, returning RRF order: %s", exc)
            modal_seconds += max(0.0, self._timer() - started)
            return QueryResult(
                hits=hits,
                query=query,
                degraded=True,
                confidence="unknown",
                modal_seconds=round(modal_seconds, 4),
                modal_cost_usd=self._cost(modal_seconds),
            )
        modal_seconds += max(0.0, self._timer() - started)
        result = self._scored_result(query, hits, scores)
        result.modal_seconds = round(modal_seconds, 4)
        result.modal_cost_usd = self._cost(modal_seconds)
        return result

    def _rerank_many(
        self, questions: List[str], hit_lists: List[List[Dict[str, Any]]]
    ) -> tuple[List[QueryResult], float]:
        if self._reranker is None:
            return [
                QueryResult(query=question, hits=hits, confidence="unknown")
                for question, hits in zip(questions, hit_lists)
            ], 0.0

        results: List[Optional[QueryResult]] = [None] * len(questions)
        active = []
        for index, (question, hits) in enumerate(zip(questions, hit_lists)):
            if hits:
                active.append((index, question, hits))
            else:
                results[index] = QueryResult(query=question, hits=[], confidence="unknown")
        if not active:
            return [result for result in results if result is not None], 0.0

        started = self._timer()
        try:
            scores = self._reranker.rerank_batch(
                [question for _, question, _ in active],
                [[hit["chunk_text"] for hit in hits] for _, _, hits in active],
            )
        except ModalUnavailableError as exc:
            logger.warning("Reranker unavailable, returning RRF order: %s", exc)
            elapsed = max(0.0, self._timer() - started)
            for index, question, hits in active:
                results[index] = QueryResult(
                    hits=hits, query=question, degraded=True, confidence="unknown"
                )
            return [result for result in results if result is not None], elapsed

        elapsed = max(0.0, self._timer() - started)
        if len(scores) != len(active):
            logger.warning("Reranker returned %d batches for %d queries", len(scores), len(active))
            for index, question, hits in active:
                results[index] = QueryResult(
                    hits=hits, query=question, degraded=True, confidence="unknown"
                )
            return [result for result in results if result is not None], elapsed

        for (index, question, hits), group_scores in zip(active, scores):
            if len(group_scores) != len(hits):
                logger.warning(
                    "Reranker returned %d scores for %d hits", len(group_scores), len(hits)
                )
                results[index] = QueryResult(
                    hits=hits, query=question, degraded=True, confidence="unknown"
                )
                continue
            results[index] = self._scored_result(question, hits, group_scores)
        return [result for result in results if result is not None], elapsed

    def _scored_result(
        self, query: str, hits: List[Dict[str, Any]], scores: List[float]
    ) -> QueryResult:
        ranked = sorted(
            ({**h, "rerank_score": s} for h, s in zip(hits, scores)),
            key=lambda h: h["rerank_score"],
            reverse=True,
        )
        best = ranked[0]["rerank_score"]
        confidence = "ok" if best >= self._low_threshold else "low"
        return QueryResult(hits=ranked, query=query, confidence=confidence)

    def _embed(self, query: str) -> tuple[Optional[List[float]], float]:
        """Embed the query; also return how long the Modal call took."""
        if self._clock() < self._skip_modal_until:
            return None, 0.0
        started = self._timer()
        try:
            vector = self._embeddings.embed_query(query)
        except ModalBusyError as exc:
            logger.warning("Modal admission busy, degrading this search to BM25: %s", exc)
            return None, max(0.0, self._timer() - started)
        except ModalUnavailableError as exc:
            logger.warning("Modal unavailable, degrading to BM25: %s", exc)
            self._skip_modal_until = self._clock() + self._cooldown
            return None, max(0.0, self._timer() - started)
        return vector, max(0.0, self._timer() - started)

    def _embed_many(
        self, questions: List[str]
    ) -> tuple[Optional[List[List[float]]], float]:
        """Embed every sub-question at once; also return elapsed Modal time."""
        if self._clock() < self._skip_modal_until:
            return None, 0.0
        started = self._timer()
        try:
            vectors = self._embeddings.embed_queries(questions)
        except ModalBusyError as exc:
            logger.warning("Modal admission busy, degrading this search to BM25: %s", exc)
            return None, max(0.0, self._timer() - started)
        except ModalUnavailableError as exc:
            logger.warning("Modal unavailable, degrading to BM25: %s", exc)
            self._skip_modal_until = self._clock() + self._cooldown
            return None, max(0.0, self._timer() - started)
        return vectors, max(0.0, self._timer() - started)
