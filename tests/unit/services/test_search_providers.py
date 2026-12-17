"""TinyFishSearcher / ExaSearcher: query -> list of URLs, errors raised for the chain."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest
from src.services.ingestion.search_providers import ExaSearcher, SearchProviderError, TinyFishSearcher


class Fake:
    def __init__(self, body):
        self.body, self.status, self.requests = body, 200, []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _reply(self):
                data = json.dumps(outer.body).encode()
                self.send_response(outer.status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                outer.requests.append(("GET", self.path, dict(self.headers), None))
                self._reply()

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                outer.requests.append(("POST", self.path, dict(self.headers), json.loads(self.rfile.read(n))))
                self._reply()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def tf():
    fake = Fake({"results": [{"position": 1, "url": "https://a.com/1"}, {"position": 2, "url": "https://a.com/2"}]})
    yield fake, TinyFishSearcher(api_key="k", base_url=fake.url)
    fake.stop()


@pytest.fixture
def exa():
    fake = Fake({"results": [{"url": "https://a.com/1"}, {"url": "https://a.com/2"}]})
    yield fake, ExaSearcher(api_key="k", base_url=fake.url)
    fake.stop()


def test_tinyfish_search_sends_query_and_key_and_returns_urls(tf):
    fake, searcher = tf

    assert searcher("site:a.com blog") == ["https://a.com/1", "https://a.com/2"]
    method, path, headers, _ = fake.requests[0]
    assert method == "GET" and headers["X-API-Key"] == "k"
    assert parse_qs(urlparse(path).query)["query"] == ["site:a.com blog"]


def test_exa_search_sends_query_and_key_and_returns_urls(exa):
    fake, searcher = exa

    assert searcher("site:a.com blog") == ["https://a.com/1", "https://a.com/2"]
    method, path, headers, body = fake.requests[0]
    assert method == "POST" and path == "/search" and headers["x-api-key"] == "k"
    assert body["query"] == "site:a.com blog" and body["numResults"] >= 10


@pytest.mark.parametrize("fixture", ["tf", "exa"])
@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_errors_are_raised(request, fixture, status):
    fake, searcher = request.getfixturevalue(fixture)
    fake.status = status
    with pytest.raises(SearchProviderError):
        searcher("q")


@pytest.mark.parametrize("fixture", ["tf", "exa"])
def test_a_service_that_is_down_is_raised(request, fixture):
    fake, searcher = request.getfixturevalue(fixture)
    fake.stop()
    with pytest.raises(SearchProviderError):
        searcher("q")
