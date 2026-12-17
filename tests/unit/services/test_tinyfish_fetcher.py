"""TinyFishFetcher adapts the TinyFish Fetch HTTP API to the fetch-chain provider shape.

A local HTTP server plays TinyFish (endpoint, X-API-Key header and response fields
follow https://docs.tinyfish.ai/fetch-api/reference). It says nothing about real
extraction quality.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from src.services.ingestion.fetch_chain import ProviderError
from src.services.ingestion.tinyfish import TinyFishFetcher


class FakeTinyFish:
    def __init__(self):
        self.requests = []
        self.status = 200
        self.headers = {}
        self.body = {
            "results": [
                {
                    "url": "https://a.com/p",
                    "final_url": "https://a.com/p/",
                    "title": "A post",
                    "text": "# A post\n\nbody",
                    "author": "Ada",
                    "published_date": "2026-03-01T10:00:00Z",
                    "image_links": ["https://a.com/i.png"],
                }
            ],
            "errors": [],
        }

    def start(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                outer.requests.append((dict(self.headers), json.loads(self.rfile.read(n))))
                payload = json.dumps(outer.body).encode()
                self.send_response(outer.status)
                for k, v in outer.headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def tinyfish():
    fake = FakeTinyFish().start()
    yield fake
    fake.stop()


def make(fake, **kw):
    return TinyFishFetcher(api_key="k", base_url=fake.url, timeout_seconds=5.0, **kw)


def test_a_fetched_page_is_mapped_and_the_request_carries_key_and_options(tinyfish):
    page = make(tinyfish)("https://a.com/p")

    assert (page.url, page.final_url, page.title) == ("https://a.com/p", "https://a.com/p/", "A post")
    assert page.markdown == "# A post\n\nbody"
    assert page.authors == ["Ada"]
    assert page.published_date.year == 2026 and page.published_date.month == 3
    assert page.image_links == ["https://a.com/i.png"]
    headers, body = tinyfish.requests[0]
    assert headers["X-API-Key"] == "k"
    assert body["urls"] == ["https://a.com/p"]
    assert body["format"] == "markdown" and body["image_links"] is True


def test_rate_limit_becomes_a_retryable_error_using_retry_after(tinyfish):
    tinyfish.status = 429
    tinyfish.headers = {"Retry-After": "7"}

    with pytest.raises(ProviderError) as exc:
        make(tinyfish)("https://a.com/p")

    assert exc.value.retry_after == 7.0


def test_rate_limit_without_retry_after_still_backs_off_a_little(tinyfish):
    tinyfish.status = 429

    with pytest.raises(ProviderError) as exc:
        make(tinyfish)("https://a.com/p")

    assert exc.value.retry_after and exc.value.retry_after > 0


@pytest.mark.parametrize("status", [401, 500, 503])
def test_other_http_errors_are_plain_provider_errors(tinyfish, status):
    tinyfish.status = status

    with pytest.raises(ProviderError) as exc:
        make(tinyfish)("https://a.com/p")

    assert exc.value.retry_after is None


def test_a_per_url_error_in_a_200_response_is_a_provider_error(tinyfish):
    tinyfish.body = {"results": [], "errors": [{"url": "https://a.com/p", "error": "timeout"}]}

    with pytest.raises(ProviderError, match="timeout"):
        make(tinyfish)("https://a.com/p")


def test_an_empty_page_is_a_provider_error_so_the_next_provider_gets_a_turn(tinyfish):
    tinyfish.body["results"][0]["text"] = "   "

    with pytest.raises(ProviderError, match="empty"):
        make(tinyfish)("https://a.com/p")


def test_a_service_that_is_down_is_a_provider_error(tinyfish):
    fetcher = make(tinyfish)
    tinyfish.stop()

    with pytest.raises(ProviderError):
        fetcher("https://a.com/p")


def test_an_unparseable_or_missing_date_is_just_unknown(tinyfish):
    tinyfish.body["results"][0]["published_date"] = "last Tuesday-ish"
    assert make(tinyfish)("https://a.com/p").published_date is None

    tinyfish.body["results"][0]["published_date"] = None
    assert make(tinyfish)("https://a.com/p").published_date is None
