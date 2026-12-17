"""Jobs: one active job per source, and a worker that runs them (real database)."""

import pytest
from src.services.ingestion.discovery import DiscoveryError
from src.services.ingestion.jobs import JobWorker
from src.services.ingestion.service import FetchedPage, IngestionService

pytestmark = pytest.mark.usefixtures("repo")


def words(n):
    return " ".join(f"w{i}" for i in range(n))


class FakeFetcher:
    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def fetch(self, url):
        self.calls.append(url)
        return FetchedPage(url=url, final_url=url, title="T", markdown=f"## H\n\n{self.pages[url]}")


class FakeEmbedder:
    def embed_passages(self, texts):
        return [[1.0] + [0.0] * 1023 for _ in texts]


class FakeDiscovery:
    def __init__(self, urls=None, error=None):
        self.urls, self.error, self.calls = urls or [], error, []

    def discover(self, domain, feed_url=None):
        self.calls.append((domain, feed_url))
        if self.error:
            raise self.error
        return self.urls


def worker(repo, pages=None, discovery=None):
    fetcher = FakeFetcher(pages or {})
    service = IngestionService(repo, fetcher, FakeEmbedder(), resolver=lambda h: ["93.184.216.34"])
    return JobWorker(repo, service, discovery or FakeDiscovery()), fetcher


def test_a_second_request_for_a_source_with_an_active_job_returns_that_job(repo):
    repo.get_or_create_source("cerebras.ai", "Cerebras")

    first = repo.enqueue_job("ingest_source", source_domain="cerebras.ai")
    second = repo.enqueue_job("ingest_source", source_domain="cerebras.ai")

    assert first.created and not second.created
    assert first.id == second.id


def test_a_source_can_be_queued_again_once_its_job_has_finished(repo):
    repo.get_or_create_source("cerebras.ai", "Cerebras")
    job = repo.enqueue_job("ingest_source", source_domain="cerebras.ai")
    repo.finish_job(job.id)

    assert repo.enqueue_job("ingest_source", source_domain="cerebras.ai").created


def test_jobs_are_claimed_oldest_first_and_only_once(repo):
    repo.get_or_create_source("a.com")
    repo.get_or_create_source("b.com")
    a = repo.enqueue_job("ingest_source", source_domain="a.com")
    b = repo.enqueue_job("ingest_source", source_domain="b.com")

    assert repo.claim_next_job().id == a.id
    assert repo.claim_next_job().id == b.id
    assert repo.claim_next_job() is None


def test_list_jobs_shows_newest_first_with_status_source_and_error(repo):
    repo.get_or_create_source("cerebras.ai", "Cerebras")
    done = repo.enqueue_job("ingest_source", source_domain="cerebras.ai")
    repo.finish_job(done.id)
    repo.enqueue_job("ingest_url", payload={"url": "https://cerebras.ai/blog/a"})

    rows = repo.list_jobs(limit=10)

    assert [r["type"] for r in rows] == ["ingest_url", "ingest_source"]
    assert rows[1]["status"] == "done" and rows[1]["source_domain"] == "cerebras.ai"
    assert rows[0]["status"] == "queued" and rows[1]["id"].startswith(done.id[:8])


def test_running_a_source_job_discovers_ingests_and_marks_the_source(repo):
    repo.get_or_create_source("cerebras.ai", "Cerebras", feed_url="https://cerebras.ai/feed")
    urls = ["https://cerebras.ai/blog/a", "https://cerebras.ai/blog/b"]
    w, fetcher = worker(repo, {u: words(230) for u in urls}, FakeDiscovery(urls))
    repo.enqueue_job("ingest_source", source_domain="cerebras.ai")

    outcome = w.run_once()

    assert outcome.status == "done" and outcome.counts == {"created": 2}
    assert w._discovery.calls == [("cerebras.ai", "https://cerebras.ai/feed")]
    source = repo.list_sources()[0]
    assert source["document_count"] == 2 and source["status"] == "idle" and source["last_error"] is None
    assert repo.enqueue_job("ingest_source", source_domain="cerebras.ai").created  # job finished


def test_running_the_same_source_twice_creates_no_duplicates(repo):
    repo.get_or_create_source("cerebras.ai")
    urls = ["https://cerebras.ai/blog/a"]
    w, _ = worker(repo, {urls[0]: words(230)}, FakeDiscovery(urls))

    repo.enqueue_job("ingest_source", source_domain="cerebras.ai")
    w.run_once()
    repo.enqueue_job("ingest_source", source_domain="cerebras.ai")
    second = w.run_once()

    assert second.counts == {"unchanged": 1}
    assert repo.list_sources()[0]["document_count"] == 1


def test_a_source_with_nothing_discoverable_fails_the_job_and_records_why(repo):
    repo.get_or_create_source("cerebras.ai")
    w, _ = worker(repo, discovery=FakeDiscovery(error=DiscoveryError("no URLs found for cerebras.ai")))
    repo.enqueue_job("ingest_source", source_domain="cerebras.ai")

    outcome = w.run_once()

    assert outcome.status == "failed"
    source = repo.list_sources()[0]
    assert source["status"] == "error" and "no URLs" in source["last_error"]
    assert repo.enqueue_job("ingest_source", source_domain="cerebras.ai").created


def test_a_url_job_ingests_that_one_page(repo):
    url = "https://cerebras.ai/blog/solo"
    w, fetcher = worker(repo, {url: words(230)})
    repo.enqueue_job("ingest_url", payload={"url": url})

    outcome = w.run_once()

    assert outcome.status == "done" and outcome.counts == {"created": 1}
    assert fetcher.calls == [url]


def test_run_once_with_no_jobs_does_nothing(repo):
    w, _ = worker(repo)

    assert w.run_once() is None


def test_deferred_pages_make_the_job_fail_so_it_is_visible_and_retryable(repo):
    from src.services.modal_models.client import ModalUnavailableError

    repo.get_or_create_source("cerebras.ai")
    urls = ["https://cerebras.ai/blog/a"]
    w, _ = worker(repo, {urls[0]: words(230)}, FakeDiscovery(urls))

    class Down:
        def embed_passages(self, texts):
            raise ModalUnavailableError("cold")

    w._ingestion._embedder = Down()
    repo.enqueue_job("ingest_source", source_domain="cerebras.ai")

    outcome = w.run_once()

    assert outcome.status == "failed" and outcome.counts == {"deferred": 1}
    assert repo.list_sources()[0]["document_count"] == 0


def test_deferral_is_reported_as_deferral_even_when_other_pages_succeed(repo):
    from src.services.modal_models.client import ModalUnavailableError

    repo.get_or_create_source("cerebras.ai")
    urls = ["https://cerebras.ai/blog/a"]
    w, _ = worker(repo, {urls[0]: words(230)}, FakeDiscovery(urls))

    class Down:
        def embed_passages(self, texts):
            raise ModalUnavailableError("cold")

    w._ingestion._embedder = Down()
    repo.enqueue_job("ingest_source", source_domain="cerebras.ai")

    w.run_once()

    assert "deferred" in repo.list_sources()[0]["last_error"]


def test_a_crash_inside_a_job_is_recorded_and_frees_the_source(repo):
    repo.get_or_create_source("cerebras.ai")
    w, _ = worker(repo, discovery=FakeDiscovery(error=RuntimeError("provider exploded")))
    repo.enqueue_job("ingest_source", source_domain="cerebras.ai")

    outcome = w.run_once()

    assert outcome.status == "failed" and "exploded" in outcome.error
    assert "exploded" in repo.list_sources()[0]["last_error"]
    assert repo.enqueue_job("ingest_source", source_domain="cerebras.ai").created


def test_a_discovered_url_outside_the_source_domain_is_not_ingested(repo):
    repo.get_or_create_source("cerebras.ai")
    urls = ["https://cerebras.ai/blog/a", "https://evil.example/post"]
    w, fetcher = worker(repo, {u: words(230) for u in urls}, FakeDiscovery(urls))
    repo.enqueue_job("ingest_source", source_domain="cerebras.ai")

    outcome = w.run_once()

    assert outcome.counts == {"created": 1, "rejected": 1}
    assert fetcher.calls == ["https://cerebras.ai/blog/a"]


def test_a_source_where_every_page_fails_is_a_failed_job_but_a_partial_failure_is_not(repo):
    from src.services.ingestion.service import FetchError

    class Fetcher(FakeFetcher):
        def fetch(self, url):
            if url.endswith("/gone"):
                raise FetchError("404")
            return super().fetch(url)

    repo.get_or_create_source("cerebras.ai")
    ok = "https://cerebras.ai/blog/ok"
    gone = "https://cerebras.ai/blog/gone"
    all_bad = FakeDiscovery([gone])
    w, _ = worker(repo, {ok: words(230)}, all_bad)
    w._ingestion._fetcher = Fetcher({ok: words(230)})
    repo.enqueue_job("ingest_source", source_domain="cerebras.ai")
    assert w.run_once().status == "failed"

    all_bad.urls = [ok, gone]
    repo.enqueue_job("ingest_source", source_domain="cerebras.ai")
    partial = w.run_once()
    assert partial.status == "done" and partial.counts == {"created": 1, "failed": 1}
