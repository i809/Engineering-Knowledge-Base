"""Parallel Extract and Crawl4AI adapters, against local fake HTTP servers.

Request/response fields follow docs.parallel.ai (POST /v1/extract, x-api-key), the
Crawl4AI cloud API (POST /tools/scrape, POST /tools/scan) and the Crawl4AI docker API
(POST /crawl). Real extraction quality is not tested here.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from src.services.ingestion.crawl4ai import Crawl4AIFetcher
from src.services.ingestion.fetch_chain import ProviderError
from src.services.ingestion.parallel import ParallelFetcher


class Fake:
    def __init__(self, body):
        self.body, self.status, self.headers, self.requests = body, 200, {}, []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                outer.requests.append((self.path, dict(self.headers), json.loads(self.rfile.read(n))))
                data = json.dumps(outer.body).encode()
                self.send_response(outer.status)
                for k, v in outer.headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


PARALLEL_OK = {
    "results": [
        {"url": "https://a.com/p", "title": "A post", "publish_date": "2026-03-01",
         "full_content": "# A post\n\nbody", "excerpts": []}
    ],
    "errors": [],
}
CRAWL_OK = {
    "success": True,
    "results": [
        {"url": "https://a.com/p", "redirected_url": "https://a.com/p/", "success": True,
         "markdown": {"raw_markdown": "# A post\n\nbody"}, "metadata": {"title": "A post"}}
    ],
}
KINDS = {
    "parallel": (lambda f: ParallelFetcher(api_key="k", base_url=f.url, timeout_seconds=5), PARALLEL_OK),
    "crawl4ai": (lambda f: Crawl4AIFetcher(base_url=f.url, timeout_seconds=5), CRAWL_OK),
}


@pytest.fixture(params=list(KINDS))
def setup(request):
    make, ok = KINDS[request.param]
    fake = Fake(json.loads(json.dumps(ok)))
    yield request.param, fake, make(fake), ok
    fake.stop()


def test_a_page_is_mapped_to_markdown_and_title(setup):
    kind, fake, fetcher, _ = setup

    page = fetcher("https://a.com/p")

    assert page.markdown == "# A post\n\nbody" and page.title == "A post"
    assert page.url == "https://a.com/p"
    path, headers, body = fake.requests[0]
    assert body["urls"] == ["https://a.com/p"]
    if kind == "parallel":
        assert path == "/v1/extract" and headers["x-api-key"] == "k"
        assert body["advanced_settings"]["full_content"]
        assert page.published_date.year == 2026
    else:
        assert path == "/crawl"
        assert page.final_url == "https://a.com/p/"


@pytest.mark.parametrize("status", [401, 500])
def test_http_errors_are_plain_provider_errors(setup, status):
    _, fake, fetcher, _ = setup
    fake.status = status
    with pytest.raises(ProviderError) as exc:
        fetcher("https://a.com/p")
    assert exc.value.retry_after is None


def test_rate_limit_is_retryable(setup):
    _, fake, fetcher, _ = setup
    fake.status, fake.headers = 429, {"Retry-After": "3"}
    with pytest.raises(ProviderError) as exc:
        fetcher("https://a.com/p")
    assert exc.value.retry_after == 3.0


def test_a_failed_page_is_a_provider_error(setup):
    kind, fake, fetcher, _ = setup
    if kind == "parallel":
        fake.body = {"results": [], "errors": [{"url": "https://a.com/p", "error_type": "fetch_failed"}]}
    else:
        fake.body = {"success": True, "results": [{"success": False, "error_message": "fetch_failed"}]}
    with pytest.raises(ProviderError, match="fetch_failed"):
        fetcher("https://a.com/p")


def test_an_empty_page_is_a_provider_error(setup):
    kind, fake, fetcher, _ = setup
    if kind == "parallel":
        fake.body["results"][0]["full_content"] = " "
    else:
        fake.body["results"][0]["markdown"] = {"raw_markdown": " "}
    with pytest.raises(ProviderError, match="empty"):
        fetcher("https://a.com/p")


def test_a_service_that_is_down_is_a_provider_error(setup):
    _, fake, fetcher, _ = setup
    fake.stop()
    with pytest.raises(ProviderError):
        fetcher("https://a.com/p")


def test_crawl4ai_accepts_markdown_as_a_plain_string():
    fake = Fake({"success": True, "results": [{"success": True, "markdown": "plain body", "metadata": {}}]})
    try:
        page = Crawl4AIFetcher(base_url=fake.url)("https://a.com/p")
    finally:
        fake.stop()
    assert page.markdown == "plain body" and page.final_url == "https://a.com/p"


CRAWL_LINKS = {
    "success": True,
    "results": [
        {
            "success": True,
            "links": {
                "internal": [{"href": "https://a.com/blog/one"}, {"href": "https://a.com/blog/two"}],
                "external": [{"href": "https://other.com/x"}],
            },
        }
    ],
}


def test_crawl4ai_can_discover_the_links_on_a_site():
    from src.services.ingestion.crawl4ai import Crawl4AIDiscovery

    fake = Fake(json.loads(json.dumps(CRAWL_LINKS)))
    try:
        urls = Crawl4AIDiscovery(base_url=fake.url, timeout_seconds=5)("a.com")
    finally:
        fake.stop()

    assert urls == ["https://a.com/blog/one", "https://a.com/blog/two", "https://other.com/x"]
    path, _, body = fake.requests[0]
    assert path == "/crawl" and body["urls"] == ["https://a.com/"]


def test_crawl4ai_discovery_failure_is_a_provider_error():
    from src.services.ingestion.crawl4ai import Crawl4AIDiscovery

    fake = Fake({"success": True, "results": [{"success": False, "error_message": "blocked"}]})
    try:
        with pytest.raises(ProviderError, match="blocked"):
            Crawl4AIDiscovery(base_url=fake.url, timeout_seconds=5)("a.com")
    finally:
        fake.stop()


CLOUD_SCRAPE = {
    "data": {
        "markdown": "# Cloud page\n\nbody",
        "final_url": "https://a.com/p/",
        "ok": True,
        "engine": "browser-light",
    }
}


def test_crawl4ai_cloud_scrapes_a_page_with_the_api_key():
    from src.services.ingestion.crawl4ai import Crawl4AICloudFetcher

    fake = Fake(json.loads(json.dumps(CLOUD_SCRAPE)))
    try:
        page = Crawl4AICloudFetcher(api_key="k", base_url=fake.url, timeout_seconds=5)("https://a.com/p")
    finally:
        fake.stop()

    assert page.markdown == "# Cloud page\n\nbody"
    assert page.title == "Cloud page"  # no title field in the reply: first heading
    assert page.final_url == "https://a.com/p/"
    path, headers, body = fake.requests[0]
    assert path == "/tools/scrape"
    assert headers["Authorization"] == "Bearer k"
    assert body == {"url": "https://a.com/p"}


def test_crawl4ai_cloud_returns_rows_of_urls_for_a_site():
    from src.services.ingestion.crawl4ai import Crawl4AICloudDiscovery

    fake = Fake({"rows": [{"url": "https://a.com/blog/one"}, {"url": "https://a.com/blog/two"}]})
    try:
        urls = Crawl4AICloudDiscovery(api_key="k", base_url=fake.url, timeout_seconds=5)("a.com")
    finally:
        fake.stop()

    assert urls == ["https://a.com/blog/one", "https://a.com/blog/two"]
    path, headers, body = fake.requests[0]
    assert path == "/tools/scan"
    assert headers["Authorization"] == "Bearer k"
    assert body["domain"] == "a.com"


def test_crawl4ai_cloud_rate_limit_is_retryable():
    from src.services.ingestion.crawl4ai import Crawl4AICloudFetcher

    fake = Fake(
        {
            "error": "plan_limit",
            "failure": {"reason": "rate_limited", "retry": True, "retry_after_s": 12},
        }
    )
    fake.status = 429
    try:
        with pytest.raises(ProviderError) as exc:
            Crawl4AICloudFetcher(api_key="k", base_url=fake.url, timeout_seconds=5)("https://a.com/p")
    finally:
        fake.stop()

    assert exc.value.retry_after == 12.0


def test_crawl4ai_cloud_target_failure_is_not_retried():
    from src.services.ingestion.crawl4ai import Crawl4AICloudFetcher

    fake = Fake({"error": "target_blocked", "failure": {"reason": "target_blocked", "retry": False}})
    fake.status = 424
    try:
        with pytest.raises(ProviderError, match="target_blocked") as exc:
            Crawl4AICloudFetcher(api_key="k", base_url=fake.url, timeout_seconds=5)("https://a.com/p")
    finally:
        fake.stop()

    assert exc.value.retry_after is None


def test_crawl4ai_cloud_empty_page_is_a_provider_error():
    from src.services.ingestion.crawl4ai import Crawl4AICloudFetcher

    fake = Fake({"data": {"markdown": " ", "ok": True}})
    try:
        with pytest.raises(ProviderError, match="empty"):
            Crawl4AICloudFetcher(api_key="k", base_url=fake.url, timeout_seconds=5)("https://a.com/p")
    finally:
        fake.stop()
