"""HTTP client for the Modal-hosted embedding + reranker service."""

import logging
import threading
import time
from typing import List, Optional

import httpx
from src.observability.metrics import (
    MODAL_BACKPRESSURE_REJECTIONS_TOTAL,
    MODAL_FAILURES_TOTAL,
    MODAL_QUEUE_WAIT_SECONDS,
    MODAL_REQUEST_DURATION_SECONDS,
    MODAL_REQUESTS_IN_FLIGHT,
)

logger = logging.getLogger(__name__)


def _failure_reason(exc: Exception) -> str:
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if isinstance(exc, httpx.HTTPStatusError):
        return "http_error"
    if isinstance(exc, httpx.HTTPError):
        return "unreachable"
    return "invalid_response"


class ModalUnavailableError(RuntimeError):
    """Modal service is down, too slow, or rejected the request."""


class ModalBusyError(ModalUnavailableError):
    """The app's Modal admission limit had no free slot within the bounded wait."""


class ModalModelsClient:
    """Sync client for modal_app/models_service.py (/embed and /rerank).

    One timeout covers everything, cold start included (container boot + weight load):
    a request that arrives while the container is booting simply waits for it. An error
    means the service is really down (unreachable, stopped, rejected or never came up).
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout_seconds: float = 180.0,
        embed_batch_size: int = 64,
        max_concurrent_requests: int = 2,
        queue_timeout_seconds: float = 5.0,
    ):
        if max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be at least 1")
        if queue_timeout_seconds < 0:
            raise ValueError("queue_timeout_seconds must not be negative")
        self.base_url = base_url.rstrip("/")
        self.embed_batch_size = embed_batch_size
        self.max_concurrent_requests = max_concurrent_requests
        self.queue_timeout_seconds = queue_timeout_seconds
        self._admission = threading.BoundedSemaphore(max_concurrent_requests)
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(timeout_seconds, connect=30.0),
        )

    def _acquire_slot(self, operation: str) -> None:
        """Wait briefly for one of this process's Modal slots, or fail fast as busy."""
        started = time.perf_counter()
        acquired = self._admission.acquire(timeout=self.queue_timeout_seconds)
        MODAL_QUEUE_WAIT_SECONDS.labels(operation=operation).observe(
            max(0.0, time.perf_counter() - started)
        )
        if acquired:
            return
        MODAL_BACKPRESSURE_REJECTIONS_TOTAL.labels(operation=operation).inc()
        MODAL_FAILURES_TOTAL.labels(operation=operation, reason="busy").inc()
        raise ModalBusyError(
            f"Modal {operation} busy: no concurrency slot within "
            f"{self.queue_timeout_seconds:g}s"
        )

    def _post(self, path: str, payload: dict, timeout: Optional[float] = None) -> dict:
        operation = path.strip("/") or "unknown"
        if not self.base_url:
            MODAL_FAILURES_TOTAL.labels(
                operation=operation, reason="unconfigured"
            ).inc()
            raise ModalUnavailableError("MODAL__BASE_URL is not configured")
        self._acquire_slot(operation)
        started = time.perf_counter()
        MODAL_REQUESTS_IN_FLIGHT.inc()
        try:
            try:
                resp = self._client.post(
                    f"{self.base_url}{path}",
                    json=payload,
                    **({"timeout": timeout} if timeout is not None else {}),
                )
                resp.raise_for_status()
                return resp.json()
            except (httpx.HTTPError, ValueError) as exc:
                MODAL_FAILURES_TOTAL.labels(
                    operation=operation, reason=_failure_reason(exc)
                ).inc()
                raise ModalUnavailableError(f"Modal {path} failed: {exc}") from exc
            finally:
                MODAL_REQUEST_DURATION_SECONDS.labels(operation=operation).observe(
                    max(0.0, time.perf_counter() - started)
                )
        finally:
            MODAL_REQUESTS_IN_FLIGHT.dec()
            self._admission.release()

    def embed(
        self, texts: List[str], is_query: bool = False, timeout: Optional[float] = None
    ) -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(texts), self.embed_batch_size):
            batch = texts[i : i + self.embed_batch_size]
            data = self._post("/embed", {"texts": batch, "is_query": is_query}, timeout)
            out.extend(data["embeddings"])
        return out

    def rerank(
        self,
        query: str,
        documents: List[str],
        timeout: Optional[float] = None,
        max_length: Optional[int] = None,
    ) -> List[float]:
        """Return one relevance score (0-1) per document, in input order."""
        if not documents:
            return []
        scores: List[float] = []
        for i in range(0, len(documents), 100):
            payload = {"query": query, "documents": documents[i : i + 100]}
            if max_length is not None:
                payload["max_length"] = max_length
            data = self._post("/rerank", payload, timeout)
            batch_scores = data.get("scores")
            if not isinstance(batch_scores, list) or len(batch_scores) != len(payload["documents"]):
                MODAL_FAILURES_TOTAL.labels(
                    operation="rerank", reason="invalid_response"
                ).inc()
                raise ModalUnavailableError("Modal /rerank returned the wrong number of scores")
            scores.extend(batch_scores)
        return scores

    def rerank_batch(
        self,
        queries: List[str],
        documents: List[List[str]],
        timeout: Optional[float] = None,
        max_length: Optional[int] = None,
    ) -> List[List[float]]:
        """Score query-document groups in one request, preserving group order.

        Groups with no documents return an empty list. A group over the service's
        100-document cap falls back to the single-query path, which chunks it.
        """
        if len(queries) != len(documents):
            raise ValueError("queries and documents must have the same length")
        if not queries:
            return []
        if any(len(group) > 100 for group in documents):
            return [
                self.rerank(query, group, timeout, max_length)
                for query, group in zip(queries, documents)
            ]

        results: List[List[float]] = [[] for _ in queries]
        active = [(query, group) for query, group in zip(queries, documents) if group]
        if not active:
            return results

        active_positions = [i for i, group in enumerate(documents) if group]
        for start in range(0, len(active), 8):
            chunk = active[start : start + 8]
            positions = active_positions[start : start + 8]
            payload = {
                "queries": [
                    {"query": query, "documents": group} for query, group in chunk
                ]
            }
            if max_length is not None:
                payload["max_length"] = max_length
            scores = self._post("/rerank", payload, timeout).get("scores")
            if not isinstance(scores, list) or len(scores) != len(chunk):
                MODAL_FAILURES_TOTAL.labels(
                    operation="rerank", reason="invalid_response"
                ).inc()
                raise ModalUnavailableError("Modal /rerank returned mismatched batch scores")
            for position, group_scores, (_, group) in zip(positions, scores, chunk):
                if not isinstance(group_scores, list) or len(group_scores) != len(group):
                    MODAL_FAILURES_TOTAL.labels(
                        operation="rerank", reason="invalid_response"
                    ).inc()
                    raise ModalUnavailableError(
                        "Modal /rerank returned mismatched batch scores"
                    )
                results[position] = group_scores
        return results

    def health(self) -> bool:
        if not self.base_url:
            return False
        try:
            return self._client.get(f"{self.base_url}/health").status_code == 200
        except httpx.HTTPError:
            return False

    def close(self) -> None:
        self._client.close()
