"""ModalModelsClient talks to the Modal service over HTTP.

A small local HTTP server plays the Modal service, so these tests exercise real sockets,
real timeouts and real connection failures. They cannot say anything about the GPU code
or cold-start time: that needs the deployed service (modal_app/benchmark.py).
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from src.services.modal_models.client import (
    ModalBusyError,
    ModalModelsClient,
    ModalUnavailableError,
)

API_KEY = "test-key"


class FakeModal:
    """Records requests; behaviour is set per test via attributes."""

    def __init__(self):
        self.requests = []  # (path, headers, json body)
        self.status = 200
        self.delay = 0.0
        self.server = None
        self.rerank_reply = None  # optional callable(body) -> payload
        self.entered = threading.Event()

    def start(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, status, payload):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._reply(200, {"status": "ok"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length))
                outer.requests.append((self.path, dict(self.headers), body))
                outer.entered.set()
                time.sleep(outer.delay)
                if outer.status != 200:
                    return self._reply(outer.status, {"detail": "nope"})
                if self.path == "/embed":
                    # vector[0] = text length, so tests can check ordering
                    return self._reply(
                        200, {"embeddings": [[float(len(t)), 0.0] for t in body["texts"]]}
                    )
                if self.path == "/rerank":
                    if outer.rerank_reply is not None:
                        return self._reply(200, outer.rerank_reply(body))
                    if "queries" in body:
                        scores = [
                            [1.0 / (i + 1) for i in range(len(group["documents"]))]
                            for group in body["queries"]
                        ]
                        return self._reply(200, {"scores": scores})
                    return self._reply(
                        200, {"scores": [1.0 / (i + 1) for i in range(len(body["documents"]))]}
                    )
                return self._reply(404, {})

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
def modal():
    fake = FakeModal().start()
    yield fake
    fake.stop()


def make_client(url, **kw):
    kw.setdefault("timeout_seconds", 5.0)
    return ModalModelsClient(base_url=url, api_key=API_KEY, **kw)


def test_embed_sends_the_api_key_and_returns_vectors_in_input_order(modal):
    client = make_client(modal.url)

    vectors = client.embed(["a", "bbb", "cc"])

    assert [v[0] for v in vectors] == [1.0, 3.0, 2.0]
    path, headers, body = modal.requests[0]
    assert path == "/embed"
    assert headers["Authorization"] == f"Bearer {API_KEY}"
    assert body["texts"] == ["a", "bbb", "cc"]


def test_embed_marks_queries_so_the_service_applies_the_query_instruction(modal):
    client = make_client(modal.url)

    client.embed(["q"], is_query=True)
    client.embed(["p"])

    assert [r[2]["is_query"] for r in modal.requests] == [True, False]


def test_embed_splits_large_inputs_into_batches_and_keeps_order(modal):
    client = make_client(modal.url, embed_batch_size=2)
    texts = ["x" * n for n in range(1, 6)]  # lengths 1..5

    vectors = client.embed(texts)

    assert [len(r[2]["texts"]) for r in modal.requests] == [2, 2, 1]
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_rerank_returns_one_score_per_document_in_order(modal):
    client = make_client(modal.url)

    scores = client.rerank("q", ["d1", "d2", "d3"])

    assert scores == [1.0, 0.5, pytest.approx(1 / 3)]
    path, headers, body = modal.requests[0]
    assert path == "/rerank"
    assert headers["Authorization"] == f"Bearer {API_KEY}"
    assert body == {"query": "q", "documents": ["d1", "d2", "d3"]}


def test_rerank_of_nothing_makes_no_request(modal):
    assert make_client(modal.url).rerank("q", []) == []
    assert modal.requests == []


def test_batched_rerank_sends_query_groups_in_one_request_and_keeps_order(modal):
    client = make_client(modal.url)

    scores = client.rerank_batch(["q1", "q2"], [["d1", "d2"], ["d3"]])

    assert scores == [[1.0, 0.5], [1.0]]
    assert len(modal.requests) == 1
    path, _, body = modal.requests[0]
    assert path == "/rerank"
    assert body == {
        "queries": [
            {"query": "q1", "documents": ["d1", "d2"]},
            {"query": "q2", "documents": ["d3"]},
        ]
    }


def test_batched_rerank_skips_empty_groups_and_forwards_max_length(modal):
    client = make_client(modal.url)

    scores = client.rerank_batch(["q1", "q2", "q3"], [[], ["d1"], []], max_length=512)

    assert scores == [[], [1.0], []]
    assert len(modal.requests) == 1
    assert modal.requests[0][2] == {
        "queries": [{"query": "q2", "documents": ["d1"]}],
        "max_length": 512,
    }


def test_batched_rerank_splits_groups_over_the_service_limit_and_keeps_order(modal):
    client = make_client(modal.url)
    queries = [f"q{i}" for i in range(9)]
    documents = [["d"]] * 9

    scores = client.rerank_batch(queries, documents)

    assert scores == [[1.0]] * 9
    assert [len(body["queries"]) for _, _, body in modal.requests] == [8, 1]


def test_batched_rerank_falls_back_to_single_requests_for_over_100_documents(modal):
    client = make_client(modal.url)

    scores = client.rerank_batch(["q1", "q2"], [["d"] * 101, ["e"]])

    assert [len(group) for group in scores] == [101, 1]
    assert len(modal.requests) == 3
    assert all("query" in body for _, _, body in modal.requests)


def test_rerank_max_length_is_opt_in(modal):
    client = make_client(modal.url)

    client.rerank("q", ["d"], max_length=512)
    client.rerank("q", ["d"])

    assert modal.requests[0][2]["max_length"] == 512
    assert "max_length" not in modal.requests[1][2]


def test_rerank_rejects_a_response_with_the_wrong_number_of_scores(modal):
    modal.rerank_reply = lambda body: {"scores": [0.5]}
    client = make_client(modal.url)

    with pytest.raises(ModalUnavailableError, match="wrong number"):
        client.rerank("q", ["d1", "d2"])


@pytest.mark.parametrize(
    "scores",
    [
        [[1.0]],  # one group for two active queries
        [[1.0], [1.0]],  # a group has the wrong score count
        None,  # missing scores key
    ],
)
def test_batched_rerank_rejects_mismatched_scores(modal, scores):
    modal.rerank_reply = lambda body: {"scores": scores}
    client = make_client(modal.url)

    with pytest.raises(ModalUnavailableError, match="mismatched"):
        client.rerank_batch(["q1", "q2"], [["d1", "d2"], ["d3"]])


def test_reranker_wrapper_forwards_max_length_for_single_and_batch(modal):
    from src.services.reranker.client import ModalRerankerClient

    client = make_client(modal.url)
    reranker = ModalRerankerClient(client, "m", max_length=512)

    reranker.rerank("q", ["d"])
    reranker.rerank_batch(["q1"], [["d"]])

    assert [body["max_length"] for _, _, body in modal.requests] == [512, 512]


def test_modal_timeout_increments_failure_metric_and_records_latency(modal):
    from src.observability.metrics import REGISTRY

    modal.delay = 0.15
    client = ModalModelsClient(
        base_url=modal.url, api_key=API_KEY, timeout_seconds=0.05
    )
    failures_before = (
        REGISTRY.get_sample_value(
            "rag_modal_failures_total", {"operation": "embed", "reason": "timeout"}
        )
        or 0.0
    )
    duration_before = (
        REGISTRY.get_sample_value(
            "rag_modal_request_duration_seconds_count", {"operation": "embed"}
        )
        or 0.0
    )

    with pytest.raises(ModalUnavailableError):
        client.embed(["hello"])

    assert (
        REGISTRY.get_sample_value(
            "rag_modal_failures_total", {"operation": "embed", "reason": "timeout"}
        )
        or 0.0
    ) == failures_before + 1
    assert (
        REGISTRY.get_sample_value(
            "rag_modal_request_duration_seconds_count", {"operation": "embed"}
        )
        or 0.0
    ) == duration_before + 1


@pytest.mark.parametrize("status", [401, 429, 500, 503])
def test_http_errors_become_modal_unavailable(modal, status):
    modal.status = status
    client = make_client(modal.url)

    with pytest.raises(ModalUnavailableError):
        client.embed(["x"])
    with pytest.raises(ModalUnavailableError):
        client.rerank("q", ["d"])
    with pytest.raises(ModalUnavailableError):
        client.rerank_batch(["q"], [["d"]])


def test_a_per_call_timeout_gives_up_before_a_slow_cold_start_finishes(modal):
    modal.delay = 1.0  # a "cold" container
    client = make_client(modal.url, timeout_seconds=5.0)

    started = time.monotonic()
    with pytest.raises(ModalUnavailableError):
        client.embed(["x"], is_query=True, timeout=0.2)
    assert time.monotonic() - started < 0.9

    # the long default timeout (ingestion) waits it out
    assert client.embed(["x"]) == [[1.0, 0.0]]


def test_a_search_waits_for_a_cold_container_instead_of_giving_up_early(modal):
    from src.services.embeddings.sentence_transformers.factory import EmbeddingsClientWrapper
    from src.services.reranker.client import ModalRerankerClient

    modal.delay = 5.2  # longer than the old 5 s query limit: a container that is still booting
    client = make_client(modal.url, timeout_seconds=30.0)

    assert EmbeddingsClientWrapper(client, "m", 2).embed_query("x") == [1.0, 0.0]
    assert ModalRerankerClient(client, "m").rerank("q", ["a", "bb"]) == [1.0, 0.5]


def test_a_service_that_is_down_becomes_modal_unavailable(modal):
    client = make_client(modal.url)
    modal.stop()

    with pytest.raises(ModalUnavailableError):
        client.embed(["x"])


def test_unconfigured_modal_is_unavailable_and_says_which_setting_is_missing():
    client = make_client("")

    with pytest.raises(ModalUnavailableError, match="MODAL__BASE_URL"):
        client.embed(["x"])
    with pytest.raises(ModalUnavailableError, match="MODAL__BASE_URL"):
        client.rerank("q", ["d"])
    assert client.health() is False


def test_requests_over_the_concurrency_limit_fail_fast_as_busy(modal):
    from src.observability.metrics import REGISTRY

    modal.delay = 0.3
    client = make_client(
        modal.url, max_concurrent_requests=1, queue_timeout_seconds=0.05
    )
    rejections_before = (
        REGISTRY.get_sample_value(
            "rag_modal_backpressure_rejections_total", {"operation": "embed"}
        )
        or 0.0
    )
    failures_before = (
        REGISTRY.get_sample_value(
            "rag_modal_failures_total", {"operation": "embed", "reason": "busy"}
        )
        or 0.0
    )
    wait_count_before = (
        REGISTRY.get_sample_value(
            "rag_modal_queue_wait_seconds_count", {"operation": "embed"}
        )
        or 0.0
    )
    first_result = []
    first_error = []

    def first_call():
        try:
            first_result.append(client.embed(["first"]))
        except Exception as exc:  # pragma: no cover - assertion below reports it
            first_error.append(exc)

    first = threading.Thread(target=first_call)
    first.start()
    assert modal.entered.wait(2.0)
    assert (REGISTRY.get_sample_value("rag_modal_requests_in_flight") or 0.0) == 1.0

    started = time.monotonic()
    with pytest.raises(ModalBusyError, match="busy"):
        client.embed(["second"])
    assert time.monotonic() - started < 0.25

    first.join(timeout=2.0)
    assert not first.is_alive()
    assert not first_error
    assert [v[0] for v in first_result[0]] == [5.0]
    assert (REGISTRY.get_sample_value("rag_modal_requests_in_flight") or 0.0) == 0.0
    assert (
        REGISTRY.get_sample_value(
            "rag_modal_backpressure_rejections_total", {"operation": "embed"}
        )
        or 0.0
    ) == rejections_before + 1
    assert (
        REGISTRY.get_sample_value(
            "rag_modal_failures_total", {"operation": "embed", "reason": "busy"}
        )
        or 0.0
    ) == failures_before + 1
    assert (
        REGISTRY.get_sample_value(
            "rag_modal_queue_wait_seconds_count", {"operation": "embed"}
        )
        or 0.0
    ) == wait_count_before + 2


def test_modal_busy_is_a_modal_unavailable_error():
    assert issubclass(ModalBusyError, ModalUnavailableError)


def test_health_reflects_whether_the_service_answers(modal):
    client = make_client(modal.url)
    assert client.health() is True

    modal.stop()
    assert client.health() is False
