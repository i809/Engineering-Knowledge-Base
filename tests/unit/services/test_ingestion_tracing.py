"""Ingestion job tracing: one job span with nested discovery and ingestion spans."""

from contextlib import contextmanager
from types import SimpleNamespace

from src.services.ingestion.discovery import DiscoveryError
from src.services.ingestion.jobs import JobWorker


class FakeTracer:
    def __init__(self):
        self.spans = []
        self.updates = []

    @contextmanager
    def start_span(self, name, input_data=None, metadata=None):
        span = SimpleNamespace(name=name)
        self.spans.append((name, input_data))
        yield span

    def update_span(self, span, output=None, metadata=None, level=None, status_message=None):
        self.updates.append(
            {"name": span.name, "output": output, "metadata": metadata,
             "level": level, "status_message": status_message}
        )


class FakeRepo:
    def __init__(self, job):
        self.job = job
        self.finished = []
        self.runs = []

    def claim_next_job(self):
        return self.job

    def finish_job(self, job_id, error):
        self.finished.append((job_id, error))

    def mark_source_run(self, domain, error):
        self.runs.append((domain, error))


class FakeIngestion:
    def __init__(self, results):
        self.results = results
        self.approved = []

    def ingest_urls(self, urls, approved_domain=None):
        self.approved.append(approved_domain)
        return self.results


class FakeDiscovery:
    def __init__(self, urls=None, error=None):
        self.urls, self.error = urls or [], error

    def discover(self, domain, feed_url=None):
        if self.error:
            raise self.error
        return self.urls


def job(kind="ingest_source"):
    return SimpleNamespace(
        id="job-1", type=kind, source_domain="cerebras.ai", feed_url=None,
        payload={"url": "https://cerebras.ai/blog/a"},
    )


def page(status="created"):
    return SimpleNamespace(status=status, error=None)


def test_a_successful_job_traces_discovery_ingestion_and_counts():
    from src.observability.metrics import REGISTRY

    pages_before = (
        REGISTRY.get_sample_value("rag_ingestion_pages_total", {"status": "created"})
        or 0.0
    )
    jobs_before = (
        REGISTRY.get_sample_value("rag_ingestion_jobs_total", {"status": "done"})
        or 0.0
    )
    tracer = FakeTracer()
    repo = FakeRepo(job())
    worker = JobWorker(repo, FakeIngestion([page(), page("unchanged")]),
                       FakeDiscovery(["https://cerebras.ai/blog/a"]), tracer=tracer)

    outcome = worker.run_once()

    assert outcome.status == "done"
    assert [name for name, _ in tracer.spans] == ["ingestion_job", "discover_urls", "ingest_pages"]
    root = tracer.updates[-1]
    assert root["name"] == "ingestion_job"
    assert root["output"]["counts"] == {"created": 1, "unchanged": 1}
    assert root["level"] is None
    assert "latency_ms" in root["metadata"]
    assert repo.finished == [("job-1", None)]
    assert (
        REGISTRY.get_sample_value("rag_ingestion_pages_total", {"status": "created"})
        or 0.0
    ) == pages_before + 1
    assert (
        REGISTRY.get_sample_value("rag_ingestion_jobs_total", {"status": "done"})
        or 0.0
    ) == jobs_before + 1


def test_a_discovery_failure_marks_the_job_and_nested_span_as_errors():
    tracer = FakeTracer()
    repo = FakeRepo(job())
    worker = JobWorker(repo, FakeIngestion([]),
                       FakeDiscovery(error=DiscoveryError("no URLs found for cerebras.ai")),
                       tracer=tracer)

    outcome = worker.run_once()

    assert outcome.status == "failed"
    errors = [update for update in tracer.updates if update["level"] == "ERROR"]
    assert [update["name"] for update in errors] == ["discover_urls", "ingestion_job"]
    assert "no URLs found" in tracer.updates[-1]["status_message"]
    assert repo.finished == [("job-1", "no URLs found for cerebras.ai")]


def test_an_ingest_url_job_does_not_run_discovery():
    tracer = FakeTracer()
    repo = FakeRepo(job("ingest_url"))
    worker = JobWorker(repo, FakeIngestion([page()]), FakeDiscovery(), tracer=tracer)

    outcome = worker.run_once()

    assert outcome.status == "done"
    assert [name for name, _ in tracer.spans] == ["ingestion_job", "ingest_pages"]


def test_without_a_tracer_the_job_still_runs():
    repo = FakeRepo(job("ingest_url"))
    worker = JobWorker(repo, FakeIngestion([page()]), FakeDiscovery())

    assert worker.run_once().status == "done"
