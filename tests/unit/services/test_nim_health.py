"""NIM health must prove our key works, not just that the endpoint is reachable.

The hosted NIM model listing answers 200 even without credentials, so a bare GET /models
reports healthy for a client that can never generate anything.
"""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from src.services.nvidia_nim.client import NVIDIANIMClient

pytestmark = pytest.mark.asyncio


class Fake:
    """Public listing answers anyone; generation endpoints need the right bearer key."""

    def __init__(self, key="good"):
        self.key, self.requests, self.status = key, [], 200
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _reply(self, status):
                self.send_response(status)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def do_GET(self):  # the model listing is public
                outer.requests.append(("GET", self.path, self.headers.get("Authorization"), None))
                self._reply(200)

            def do_POST(self):
                import json

                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n))
                outer.requests.append(("POST", self.path, self.headers.get("Authorization"), body))
                if self.headers.get("Authorization") != f"Bearer {outer.key}":
                    return self._reply(401)
                self._reply(outer.status)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake():
    f = Fake()
    yield f
    f.stop()


def client(url, key):
    return NVIDIANIMClient(base_url=url, api_key=key, model="m")


async def test_without_an_api_key_the_endpoint_is_not_healthy_even_if_it_answers(fake, monkeypatch):
    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    c = client(fake.url, "")

    assert await c.health_check() is False
    assert fake.requests == []  # no point asking: nothing could succeed


async def test_with_a_valid_key_it_is_healthy(fake):
    assert await client(fake.url, "good").health_check() is True


async def test_with_a_rejected_key_it_is_unhealthy(fake):
    assert await client(fake.url, "wrong").health_check() is False


async def test_an_unreachable_endpoint_is_unhealthy(fake):
    c = client(fake.url, "good")
    fake.stop()

    assert await c.health_check() is False


async def test_the_probe_is_a_one_token_completion_and_is_cached_between_polls(fake):
    c = client(fake.url, "good")

    assert await c.health_check() is True
    assert await c.health_check() is True

    posts = [r for r in fake.requests if r[0] == "POST"]
    assert len(posts) == 1  # the second poll did not spend another request
    assert posts[0][1] == "/chat/completions" and posts[0][3]["max_tokens"] == 1


async def test_a_rate_limited_but_authenticated_endpoint_is_still_healthy(fake):
    fake.status = 429

    assert await client(fake.url, "good").health_check() is True


async def test_a_server_error_is_unhealthy_and_failures_are_not_cached(fake):
    c = client(fake.url, "good")
    fake.status = 500
    assert await c.health_check() is False
    assert await c.health_check() is False  # still failing: a failure must not be remembered as healthy

    fake.status = 200
    assert await c.health_check() is True


async def test_health_check_can_be_disabled(fake):
    c = NVIDIANIMClient(base_url=fake.url, api_key="", model="m", health_check_enabled=False)

    assert await c.health_check() is True
