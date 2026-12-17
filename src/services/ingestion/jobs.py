"""Job worker: claims a queued job and runs it through discovery and ingestion."""

import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, TypeVar

from src.observability.metrics import (
    INGESTION_JOBS_TOTAL,
    INGESTION_PAGES_TOTAL,
)
from src.services.ingestion.discovery import DiscoveryError

logger = logging.getLogger(__name__)

SUCCESS = {"created", "updated", "unchanged"}
PAGE_STATUSES = {"created", "updated", "unchanged", "deferred", "failed", "skipped"}
T = TypeVar("T")


@dataclass
class JobOutcome:
    job_id: str
    status: str  # done | failed
    counts: Dict[str, int] = field(default_factory=dict)
    error: Optional[str] = None


class JobWorker:
    def __init__(self, repo, ingestion, discovery, tracer=None):
        self._repo = repo
        self._ingestion = ingestion
        self._discovery = discovery
        self._tracer = tracer

    def run_once(self) -> Optional[JobOutcome]:
        job = self._repo.claim_next_job()
        if job is None:
            return None
        started = time.perf_counter()
        if self._tracer is None:
            outcome = self._run_safely(job)
        else:
            with self._tracer.start_span(
                name="ingestion_job",
                input_data={"job_id": job.id, "type": job.type, "source_domain": job.source_domain},
                metadata={"job_type": job.type},
            ) as span:
                outcome = self._run_safely(job)
                self._tracer.update_span(
                    span,
                    output={"status": outcome.status, "counts": outcome.counts, "error": outcome.error},
                    metadata={"latency_ms": round((time.perf_counter() - started) * 1000, 1)},
                    level="ERROR" if outcome.status == "failed" else None,
                    status_message=(outcome.error or "")[:500] or None,
                )
        self._repo.finish_job(job.id, outcome.error)
        if job.source_domain:
            self._repo.mark_source_run(job.source_domain, outcome.error)
        INGESTION_JOBS_TOTAL.labels(status=outcome.status).inc()
        return outcome

    def _run_safely(self, job) -> JobOutcome:
        try:
            return self._run(job)
        except Exception as exc:  # noqa: BLE001 - a crashing job must not wedge its source
            logger.exception("job %s crashed", job.id)
            return JobOutcome(job.id, "failed", error=str(exc))

    def _run(self, job) -> JobOutcome:
        if job.type == "ingest_url":
            results = self._traced(
                "ingest_pages",
                {"urls": [job.payload["url"]]},
                lambda: self._ingestion.ingest_urls([job.payload["url"]]),
            )
        else:
            try:
                urls = self._traced(
                    "discover_urls",
                    {"domain": job.source_domain, "feed_url": job.feed_url},
                    lambda: self._discovery.discover(job.source_domain, job.feed_url),
                )
            except DiscoveryError as exc:
                return JobOutcome(job.id, "failed", error=str(exc))
            results = self._traced(
                "ingest_pages",
                {"urls": len(urls), "domain": job.source_domain},
                lambda: self._ingestion.ingest_urls(urls, approved_domain=job.source_domain),
            )
        return self._summarise(job.id, results)

    def _traced(self, name: str, input_data: Dict, call: Callable[[], T]) -> T:
        """Run one discovery/ingestion step, recording latency and failures."""
        if self._tracer is None:
            return call()
        started = time.perf_counter()
        with self._tracer.start_span(name=name, input_data=input_data) as span:
            try:
                result = call()
            except Exception as exc:
                self._tracer.update_span(
                    span,
                    output={"error": str(exc)},
                    metadata={"latency_ms": round((time.perf_counter() - started) * 1000, 1)},
                    level="ERROR",
                    status_message=str(exc)[:500],
                )
                raise
            output = {"pages": len(result)} if isinstance(result, list) else {}
            self._tracer.update_span(
                span,
                output=output,
                metadata={"latency_ms": round((time.perf_counter() - started) * 1000, 1)},
            )
            return result

    @staticmethod
    def _summarise(job_id: str, results: List) -> JobOutcome:
        counts = dict(Counter(r.status for r in results))
        for status, count in counts.items():
            INGESTION_PAGES_TOTAL.labels(
                status=status if status in PAGE_STATUSES else "other"
            ).inc(count)
        problems = [r for r in results if r.status not in SUCCESS]
        if counts.get("deferred"):
            error = f"{counts['deferred']} page(s) deferred: embedding service unavailable"
        elif problems and not any(r.status in SUCCESS for r in results):
            error = f"no page could be ingested: {problems[0].error or problems[0].status}"
        else:
            error = None
        return JobOutcome(job_id, "failed" if error else "done", counts, error)
