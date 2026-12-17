"""Image gate: decide cheaply whether an image is worth describing.

The SVG rule reads the file as text (no XML parser, so hostile files cannot hurt us).
Three answers: True = a labelled diagram, False = an icon or logo, None = cannot tell.
"""

import time

from src.services.ingestion.image_gate import svg_verdict


def svg(body: str) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">{body}</svg>'


def paths(n: int) -> str:
    return "".join(f'<path d="M{i} 0L10 10"/>' for i in range(n))


def texts(*labels: str) -> str:
    return "".join(f'<text x="1" y="{i}">{label}</text>' for i, label in enumerate(labels))


def test_a_single_shape_icon_is_rejected():
    assert svg_verdict(svg(paths(1))) is False


def test_a_logo_with_a_handful_of_shapes_and_no_text_is_rejected():
    assert svg_verdict(svg(paths(6))) is False


def test_many_text_labels_make_it_a_diagram():
    labels = ("API gateway", "Auth service", "Message queue", "Worker pool", "Database")
    assert svg_verdict(svg(texts(*labels) + paths(3))) is True


def test_text_inside_tspan_counts_as_label_text():
    body = "".join(f'<text x="1" y="{i}"><tspan>Service number {i}</tspan></text>' for i in range(5))
    assert svg_verdict(svg(body)) is True


def test_a_big_figure_with_no_text_elements_is_left_to_the_classifier():
    # real benchmark charts ship their labels as outlines: 35 paths, zero <text>
    assert svg_verdict(svg(paths(35))) is None


def test_an_svg_wrapping_a_raster_image_is_left_to_the_classifier():
    assert svg_verdict(svg('<image href="data:image/png;base64,AAAA" width="10" height="10"/>')) is None


def test_two_stray_words_do_not_make_a_diagram():
    assert svg_verdict(svg(texts("Go", "Now") + paths(3))) is False


def test_garbage_is_left_to_the_classifier():
    assert svg_verdict("") is None
    assert svg_verdict("not xml at all") is None


def test_an_entity_bomb_is_just_text_and_returns_quickly():
    bomb = '<?xml version="1.0"?><!DOCTYPE l [<!ENTITY a "' + "ha" * 50 + '">' + '<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">' * 5 + "]><svg>&b;&b;</svg>"
    started = time.time()
    svg_verdict(bomb)
    assert time.time() - started < 1.0


def test_three_long_labels_are_not_yet_a_diagram():
    long = "A fairly long label for a box number"
    assert svg_verdict(svg(texts(long, long, long) + paths(3))) is None


def test_many_tiny_labels_are_not_a_diagram():
    assert svg_verdict(svg(texts("a", "b", "c", "d", "e") + paths(3))) is False


def test_markup_inside_a_label_does_not_count_as_label_text():
    body = "".join(
        f'<text><tspan class="a-very-long-style-class-name-{i}" x="0" y="0"></tspan>{c}</text>'
        for i, c in enumerate("abcd")
    )
    assert svg_verdict(svg(body + paths(3))) is not True


# ---- ImageGate: SVG rule first, classifier for the rest -----------------------------

import json  # noqa: E402
import threading  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402

import pytest  # noqa: E402
from src.services.ingestion.image_gate import ClassifyError, ImageGate, LlamaClassifyGate  # noqa: E402


class Classifier:
    def __init__(self, verdict=True):
        self.verdict, self.calls = verdict, []

    def __call__(self, url):
        self.calls.append(url)
        return self.verdict


def gate_for(files, classifier=None):
    return ImageGate(download=lambda url: (files[url], url.rsplit("/", 1)[-1]), classify=classifier)


def test_a_clear_svg_never_reaches_the_classifier():
    icon, chart = "https://x.com/i.svg", "https://x.com/c.svg"
    classifier = Classifier(verdict=True)
    labels = ("API gateway", "Auth service", "Message queue", "Worker pool", "Database")
    files = {icon: svg(paths(1)).encode(), chart: svg(texts(*labels)).encode()}
    gate = gate_for(files, classifier)

    assert (gate(icon), gate(chart)) == (False, True)
    assert classifier.calls == []


def test_an_unclear_svg_is_passed_to_the_classifier():
    url = "https://x.com/outlined.svg"
    classifier = Classifier(verdict=False)

    assert gate_for({url: svg(paths(35)).encode()}, classifier)(url) is False
    assert classifier.calls == [url]


def test_a_raster_image_goes_straight_to_the_classifier_without_being_downloaded():
    url = "https://x.com/diagram.png"
    classifier = Classifier(verdict=True)

    assert gate_for({}, classifier)(url) is True  # no files: a download would raise KeyError
    assert classifier.calls == [url]


def test_without_a_classifier_unclear_images_are_let_through():
    assert gate_for({"https://x.com/o.svg": svg(paths(35)).encode()})("https://x.com/o.svg") is True
    assert gate_for({})("https://x.com/p.png") is True


def test_svg_detection_uses_the_path_not_the_query_string():
    url = "https://x.com/render?file=chart.svg"
    classifier = Classifier(verdict=True)

    gate_for({}, classifier)(url)

    assert classifier.calls == [url]  # a raster as far as we can tell: never downloaded as text


# ---- LlamaClassifyGate: upload, classify, poll (shapes captured from the live API) ---


class FakeClassify:
    def __init__(self):
        self.requests, self.upload_status, self.create_status = [], 200, 200
        self.statuses = ["PENDING", "COMPLETED"]
        self.result = {"type": "diagram", "confidence": 0.93, "reasoning": "boxes and arrows"}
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
                outer.requests.append(("POST", self.path, self.rfile.read(n)))
                if self.path == "/api/v1/beta/files":
                    return self._reply(outer.upload_status, {"id": "file-1", "purpose": "classify"})
                self._reply(outer.create_status, {"id": "clj-1", "status": "PENDING"})

            def do_GET(self):
                outer.requests.append(("GET", self.path, b""))
                status = outer.statuses.pop(0) if len(outer.statuses) > 1 else outer.statuses[0]
                body = {"id": "clj-1", "status": status}
                if status == "COMPLETED":
                    body["result"] = outer.result
                self._reply(200, body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()


@pytest.fixture
def fake():
    f = FakeClassify()
    yield f
    f.close()


def classify_gate(fake, **kw):
    return LlamaClassifyGate(
        "key", base_url=fake.url, download=lambda u: (b"PNGDATA", "d.png"), sleep=lambda s: None, **kw
    )


def test_a_diagram_verdict_returns_true_and_follows_upload_create_poll(fake):
    assert classify_gate(fake)("https://x.com/d.png") is True
    steps = [(m, p) for m, p, _ in fake.requests]
    assert steps[0] == ("POST", "/api/v1/beta/files")
    assert steps[1] == ("POST", "/api/v2/classify")
    assert all(s == ("GET", "/api/v2/classify/clj-1") for s in steps[2:]) and len(steps) >= 4


def test_the_job_asks_for_fast_mode_with_a_diagram_rule_and_an_other_rule(fake):
    classify_gate(fake)("https://x.com/d.png")
    body = json.loads(fake.requests[1][2])
    assert body["file_input"] == "file-1"
    assert body["configuration"]["mode"] == "FAST"
    assert {r["type"] for r in body["configuration"]["rules"]} == {"diagram", "other"}
    assert b'name="purpose"' in fake.requests[0][2] and b"classify" in fake.requests[0][2]


@pytest.mark.parametrize("result", [{"type": "other", "confidence": 0.9}, {"type": None, "confidence": 0.9}])
def test_anything_but_a_diagram_verdict_returns_false(fake, result):
    fake.result = result
    assert classify_gate(fake)("https://x.com/d.png") is False


def test_a_failed_job_raises_so_the_caller_can_fail_open(fake):
    fake.statuses = ["ERROR"]
    with pytest.raises(ClassifyError, match="ERROR"):
        classify_gate(fake)("https://x.com/d.png")
    assert [m for m, _, _ in fake.requests].count("GET") == 1  # gave up at once, did not keep polling


def test_a_rejected_upload_raises(fake):
    fake.upload_status = 500
    with pytest.raises(ClassifyError):
        classify_gate(fake)("https://x.com/d.png")


def test_a_job_that_never_finishes_times_out(fake):
    fake.statuses = ["PENDING"]
    with pytest.raises(ClassifyError):
        classify_gate(fake, max_polls=3)("https://x.com/d.png")
