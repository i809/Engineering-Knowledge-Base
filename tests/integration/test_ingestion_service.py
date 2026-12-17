"""IngestionService.ingest_url(): fetch -> chunk -> embed -> store, against a real database.

Fetcher and embedder are fakes (no network, no Modal); the repository and search run on a
real ParadeDB container.
"""

from dataclasses import dataclass
from typing import List, Optional

import pytest
from src.services.ingestion.service import FetchedPage, IngestionService

pytestmark = pytest.mark.usefixtures("repo")


def words(n: int, word: str = "word") -> str:
    return " ".join(f"{word}{i}" for i in range(n))


class FakeFetcher:
    def __init__(self):
        self.pages = {}
        self.calls: List[str] = []

    def add(self, url, markdown, title="A post", final_url=None):
        self.pages[url] = FetchedPage(url=url, final_url=final_url or url, title=title, markdown=markdown)

    def fetch(self, url):
        self.calls.append(url)
        return self.pages[url]


class FakeEmbedder:
    def __init__(self):
        self.calls = 0

    def embed_passages(self, texts):
        self.calls += 1
        return [[float(len(t) % 7)] + [0.0] * 1023 for t in texts]


def public_resolver(host):
    return ["93.184.216.34"]  # a public address for any host


def make_service(repo, fetcher=None, embedder=None, **kw):
    return IngestionService(
        repo=repo,
        fetcher=fetcher or FakeFetcher(),
        embedder=embedder or FakeEmbedder(),
        resolver=kw.pop("resolver", public_resolver),
        **kw,
    )


def test_a_new_page_is_stored_and_becomes_searchable(repo):
    repo.get_or_create_source("cerebras.ai", "Cerebras")
    fetcher = FakeFetcher()
    fetcher.add(
        "https://cerebras.ai/blog/latency",
        f"## Latency\n\nWafer scale memory cut inference latency. {words(230)}",
        title="Scaling inference",
    )
    service = make_service(repo, fetcher)

    result = service.ingest_url("https://cerebras.ai/blog/latency")

    assert result.status == "created"
    assert result.chunks >= 1
    hits = repo.search_bm25("wafer scale memory", top_k=3)
    assert hits[0]["content_url"] == "https://cerebras.ai/blog/latency"
    assert hits[0]["title"] == "Scaling inference"


def test_an_unchanged_page_is_skipped_without_embedding_and_without_duplicates(repo):
    repo.get_or_create_source("cerebras.ai", "Cerebras")
    fetcher, embedder = FakeFetcher(), FakeEmbedder()
    fetcher.add("https://cerebras.ai/blog/a", f"## A\n\n{words(230)}")
    service = make_service(repo, fetcher, embedder)

    first = service.ingest_url("https://cerebras.ai/blog/a")
    second = service.ingest_url("https://cerebras.ai/blog/a")

    assert (first.status, second.status) == ("created", "unchanged")
    assert embedder.calls == 1  # the second run did not spend GPU time
    counts = {s["domain"]: s["document_count"] for s in repo.list_sources()}
    assert counts == {"cerebras.ai": 1}


def test_changed_content_replaces_the_old_chunks(repo):
    fetcher = FakeFetcher()
    fetcher.add("https://cerebras.ai/blog/a", f"## A\n\noldmarker {words(230)}")
    service = make_service(repo, fetcher)
    service.ingest_url("https://cerebras.ai/blog/a")

    fetcher.add("https://cerebras.ai/blog/a", f"## A\n\nnewmarker {words(230)}")
    result = service.ingest_url("https://cerebras.ai/blog/a")

    assert result.status == "updated"
    assert repo.search_bm25("oldmarker", 5) == []
    assert repo.search_bm25("newmarker", 5)[0]["content_url"] == "https://cerebras.ai/blog/a"


def test_modal_down_defers_the_page_and_stores_nothing(repo):
    from src.services.modal_models.client import ModalUnavailableError

    class DownEmbedder:
        def embed_passages(self, texts):
            raise ModalUnavailableError("cold start timeout")

    fetcher = FakeFetcher()
    fetcher.add("https://cerebras.ai/blog/a", f"## A\n\nuniquemarker {words(230)}")
    service = make_service(repo, fetcher, DownEmbedder())

    result = service.ingest_url("https://cerebras.ai/blog/a")

    assert result.status == "deferred"
    assert "cold start timeout" in result.error
    assert repo.list_sources() == []  # no source, document or half-indexed chunks
    assert repo.search_bm25("uniquemarker", 5) == []


DNS = {"localhost": ["127.0.0.1"], "evil.example": ["10.0.0.1"], "metadata.internal": ["169.254.169.254"]}


def mapped_resolver(host):
    return DNS.get(host, ["93.184.216.34"])


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/admin",
        "http://127.0.0.1:8000/health",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://evil.example/page",  # public-looking name that resolves to a private address
        "http://metadata.internal/x",
        "file:///etc/passwd",
        "ftp://cerebras.ai/file",
    ],
)
def test_private_internal_and_non_web_addresses_are_refused_before_any_fetch(repo, url):
    fetcher = FakeFetcher()
    service = make_service(repo, fetcher, resolver=mapped_resolver)

    result = service.ingest_url(url)

    assert result.status == "rejected"
    assert fetcher.calls == []
    assert repo.list_sources() == []


def test_a_redirect_into_the_internal_network_is_refused_and_nothing_is_stored(repo):
    fetcher = FakeFetcher()
    fetcher.add("https://cerebras.ai/go", f"## A\n\n{words(230)}", final_url="http://10.0.0.5/secret")
    service = make_service(repo, fetcher, resolver=mapped_resolver)

    result = service.ingest_url("https://cerebras.ai/go")

    assert result.status == "rejected"
    assert repo.list_sources() == []


def test_a_page_outside_the_approved_domain_is_refused(repo):
    repo.get_or_create_source("cerebras.ai", "Cerebras")
    fetcher = FakeFetcher()
    fetcher.add("https://other.com/post", f"## A\n\n{words(230)}")
    fetcher.add("https://evilcerebras.ai/post", f"## A\n\n{words(230)}")  # lookalike, not a subdomain
    fetcher.add("https://blog.cerebras.ai/post", f"## A\n\n{words(230)}")
    service = make_service(repo, fetcher, resolver=mapped_resolver)

    refused = service.ingest_url("https://other.com/post", approved_domain="cerebras.ai")
    lookalike = service.ingest_url("https://evilcerebras.ai/post", approved_domain="cerebras.ai")
    allowed = service.ingest_url("https://blog.cerebras.ai/post", approved_domain="cerebras.ai")

    assert (refused.status, lookalike.status) == ("rejected", "rejected")
    assert [s["domain"] for s in repo.list_sources()] == ["cerebras.ai"]  # nothing filed for other.com
    assert allowed.status == "created"


def test_a_failing_page_is_reported_and_does_not_stop_the_rest_of_the_batch(repo):
    from src.services.ingestion.service import FetchError

    class FlakyFetcher(FakeFetcher):
        def fetch(self, url):
            if url.endswith("/gone"):
                raise FetchError("404 not found")
            if url.endswith("/boom"):
                raise RuntimeError("provider exploded")  # unexpected, must still be contained
            return super().fetch(url)

    fetcher = FlakyFetcher()
    fetcher.add("https://cerebras.ai/blog/ok", f"## A\n\nokmarker {words(230)}")
    service = make_service(repo, fetcher)

    results = service.ingest_urls(
        ["https://cerebras.ai/blog/gone", "https://cerebras.ai/blog/boom", "https://cerebras.ai/blog/ok"]
    )

    assert [r.status for r in results] == ["failed", "failed", "created"]
    assert "404" in results[0].error and "exploded" in results[1].error
    assert repo.search_bm25("okmarker", 3)[0]["content_url"] == "https://cerebras.ai/blog/ok"


def test_a_single_url_whose_fetch_fails_returns_failed_instead_of_raising(repo):
    from src.services.ingestion.service import FetchError

    class DeadFetcher(FakeFetcher):
        def fetch(self, url):
            raise FetchError("all providers failed")

    result = make_service(repo, DeadFetcher()).ingest_url("https://cerebras.ai/blog/gone")

    assert result.status == "failed"
    assert "all providers failed" in result.error


def test_a_url_is_filed_under_its_source_or_under_manual_when_it_matches_none(repo):
    repo.get_or_create_source("cerebras.ai", "Cerebras")
    fetcher = FakeFetcher()
    fetcher.add("https://blog.cerebras.ai/post", f"## A\n\n{words(230, 'a')}")
    fetcher.add("https://example.org/essay", f"## B\n\n{words(230, 'b')}")
    service = make_service(repo, fetcher)

    service.ingest_url("https://blog.cerebras.ai/post")
    service.ingest_url("https://example.org/essay")

    counts = {s["domain"]: s["document_count"] for s in repo.list_sources()}
    assert counts == {"cerebras.ai": 1, "manual": 1}  # no stray example.org source
    manual = [h for h in repo.search_bm25("b3", 5)]
    assert manual[0]["source_domain"] == "manual"


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://cerebras.ai/blog/wafer-scale", "blog"),
        ("https://docs.cerebras.ai/guide/install", "documentation"),
        ("https://cerebras.ai/docs/api/overview", "documentation"),
        ("https://cerebras.ai/research/scaling-laws", "research"),
        ("https://cerebras.ai/papers/2026-attention", "research"),
        ("https://cerebras.ai/news/launch", "blog"),
    ],
)
def test_a_page_is_classified_as_blog_documentation_or_research_from_its_address(repo, url, expected):
    repo.get_or_create_source("cerebras.ai", "Cerebras")
    fetcher = FakeFetcher()
    fetcher.add(url, f"## A\n\ntypemarker {words(230)}")

    make_service(repo, fetcher).ingest_url(url)

    assert repo.search_bm25("typemarker", 1)[0]["content_type"] == expected
