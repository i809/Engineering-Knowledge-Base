"""LlamaParseDescriber: upload an image, poll the job, return the parsed text.

Endpoints follow the LlamaParse REST docs (/api/v1/parsing/upload, /job/{id},
/job/{id}/result/markdown) but are unverified against the live service; the local
fake only proves our side of the protocol.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from src.services.ingestion.llamaparse import DescribeError, LlamaParseDescriber


class Fake:
    def __init__(self):
        self.requests, self.upload_status, self.job_statuses, self.markdown = [], 200, ["SUCCESS"], "A diagram of things"
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _reply(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                outer.requests.append(("POST", self.path, dict(self.headers), self.rfile.read(n)))
                if outer.upload_status != 200:
                    return self._reply(outer.upload_status, {})
                self._reply(200, {"id": "job-1", "status": "PENDING"})

            def do_GET(self):
                outer.requests.append(("GET", self.path, dict(self.headers), b""))
                if self.path.endswith("/result/markdown"):
                    return self._reply(200, {"markdown": outer.markdown})
                status = outer.job_statuses.pop(0) if len(outer.job_statuses) > 1 else outer.job_statuses[0]
                self._reply(200, {"id": "job-1", "status": status})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


@pytest.fixture
def fake():
    f = Fake()
    yield f
    f.server.shutdown()
    f.server.server_close()


def make(fake, sleeps=None, **kw):
    return LlamaParseDescriber(
        api_key="k",
        base_url=fake.url,
        download=lambda url: (b"\x89PNGdata", "wafer.png"),
        sleep=(sleeps.append if sleeps is not None else lambda s: None),
        **kw,
    )


def test_describe_uploads_the_image_waits_for_the_job_and_returns_the_text(fake):
    fake.job_statuses = ["PENDING", "PENDING", "SUCCESS"]
    sleeps = []

    text = make(fake, sleeps).describe("https://a.com/wafer.png")

    assert text == "A diagram of things"
    assert len(sleeps) == 2  # waited between the polls
    method, path, headers, body = fake.requests[0]
    assert method == "POST" and path == "/api/v1/parsing/upload"
    assert headers["Authorization"] == "Bearer k"
    assert b"wafer.png" in body and b"\x89PNGdata" in body
    assert any(r[1] == "/api/v1/parsing/job/job-1/result/markdown" for r in fake.requests)


def test_a_job_that_ends_in_error_raises(fake):
    fake.job_statuses = ["PENDING", "ERROR"]

    with pytest.raises(DescribeError, match="ERROR"):
        make(fake).describe("https://a.com/wafer.png")


def test_a_job_that_never_finishes_gives_up(fake):
    fake.job_statuses = ["PENDING"]

    with pytest.raises(DescribeError, match="timed out"):
        make(fake, max_polls=3).describe("https://a.com/wafer.png")


def test_a_rejected_upload_raises(fake):
    fake.upload_status = 401

    with pytest.raises(DescribeError):
        make(fake).describe("https://a.com/wafer.png")


def test_an_image_that_cannot_be_downloaded_raises_without_calling_llamaparse(fake):
    def download(url):
        raise OSError("404")

    d = LlamaParseDescriber(api_key="k", base_url=fake.url, download=download, sleep=lambda s: None)

    with pytest.raises(DescribeError):
        d.describe("https://a.com/gone.png")
    assert fake.requests == []
