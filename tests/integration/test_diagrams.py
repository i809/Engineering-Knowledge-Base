"""Diagram chunks: images on a page are described and stored as machine-generated chunks."""

import threading

import pytest
from src.services.ingestion.service import FetchedPage, IngestionService, _is_decoration

pytestmark = pytest.mark.usefixtures("repo")

URL = "https://cerebras.ai/blog/wafer"
BODY = "## Intro\n\n" + " ".join(f"w{i}" for i in range(230))


class Fetcher:
    def __init__(self, images):
        self.images = images

    def fetch(self, url):
        return FetchedPage(url=url, final_url=url, title="Wafer post", markdown=BODY, image_links=self.images)


class Calls(list):
    """Calls made from several threads: thread-safe, and equal to any list with the same items."""

    _lock = threading.Lock()

    def append(self, item):
        with self._lock:
            super().append(item)

    def __eq__(self, other):
        return sorted(self) == sorted(other)

    __hash__ = None


class Embedder:
    def __init__(self):
        self.texts = []

    def embed_passages(self, texts):
        self.texts = list(texts)
        return [[1.0] + [0.0] * 1023 for _ in texts]


class Describer:
    def __init__(self, descriptions):
        self.descriptions, self.calls = descriptions, Calls()

    def describe(self, image_url):
        self.calls.append(image_url)
        value = self.descriptions.get(image_url)
        if isinstance(value, Exception):
            raise value
        return value


def make(repo, images, describer, **kw):
    repo.get_or_create_source("cerebras.ai", "Cerebras")
    resolver = kw.pop("resolver", lambda h: ["93.184.216.34"])
    return IngestionService(repo, Fetcher(images), Embedder(), resolver=resolver, describer=describer, **kw)


def hits(repo, query):
    return repo.search_bm25(query, 10)


def test_a_described_image_becomes_a_machine_generated_diagram_chunk_linked_to_its_page(repo):
    img = "https://cerebras.ai/img/wafer.png"
    describer = Describer({img: "Diagram showing a wafer scale engine with xylophonic interconnect between cores"})

    result = make(repo, [img], describer).ingest_url(URL)

    assert result.status == "created"
    diagram = [h for h in hits(repo, "xylophonic") if h["is_diagram"]]
    assert len(diagram) == 1
    assert diagram[0]["image_url"] == img
    assert diagram[0]["machine_generated"] is True
    assert diagram[0]["content_url"] == URL
    assert all(not h["is_diagram"] and not h["machine_generated"] for h in hits(repo, "w5"))


def test_a_failing_description_does_not_lose_the_page_or_the_other_diagrams(repo):
    bad, good = "https://cerebras.ai/img/bad.png", "https://cerebras.ai/img/good.png"
    describer = Describer({bad: RuntimeError("llamaparse down"), good: "A flowchart of the quokkaflow scheduler stages"})

    result = make(repo, [bad, good], describer).ingest_url(URL)

    assert result.status == "created"
    assert [h["image_url"] for h in hits(repo, "quokkaflow")] == [good]
    assert hits(repo, "w5")  # page text still stored


def test_images_without_a_useful_description_make_no_chunk(repo):
    a, b = "https://cerebras.ai/img/a.png", "https://cerebras.ai/img/b.png"
    describer = Describer({a: None, b: "too short"})

    make(repo, [a, b], describer).ingest_url(URL)

    assert not [h for h in hits(repo, "short") if h["is_diagram"]]
    assert repo.list_sources()[0]["document_count"] == 1


def test_only_the_first_ten_images_are_described(repo):
    images = [f"https://cerebras.ai/img/{i}.png" for i in range(15)]
    describer = Describer({})

    make(repo, images, describer).ingest_url(URL)

    assert describer.calls == images[:10]


def test_images_on_private_addresses_are_never_sent_to_the_describer(repo):
    def resolver(host):
        return ["10.0.0.5"] if host == "internal.corp" else ["93.184.216.34"]

    private = "https://internal.corp/secret.png"
    public = "https://cerebras.ai/img/ok.png"
    describer = Describer({})

    make(repo, [private, public], describer, resolver=resolver).ingest_url(URL)

    assert describer.calls == [public]


def test_the_gate_never_sees_an_address_that_failed_the_safety_check(repo):
    def resolver(host):
        return ["10.0.0.5"] if host == "internal.corp" else ["93.184.216.34"]

    private, public = "https://internal.corp/secret.png", "https://cerebras.ai/img/ok.png"
    gate = Gate({})

    make(repo, [private, public], Describer({}), resolver=resolver, gate=gate).ingest_url(URL)

    assert gate.calls == [public]  # the gate downloads images, so it must not be pointed inward


def test_duplicate_image_links_are_described_once(repo):
    img = "https://cerebras.ai/img/dup.png"
    describer = Describer({})

    make(repo, [img, img], describer).ingest_url(URL)

    assert describer.calls == [img]


@pytest.mark.parametrize(
    "skipped",
    [
        "https://cerebras.ai/assets/logo.png",
        "https://cerebras.ai/img/site-logo@2x.webp",
        "https://cerebras.ai/icons/arrow.png",
        "https://cerebras.ai/img/banner-hero.jpg",
        "https://cerebras.ai/img/avatar-jane.png",
        "https://cerebras.ai/favicon.ico",
        "https://cerebras.ai/img/spinner.svg",
        "https://cerebras.ai/img/anim.gif?track=1",
        "https://cerebras.ai/img/touch.ico",
        "https://cerebras.ai/img/SITE-LOGO.PNG",
        "https://deepmind.google/media/original_images/nav__dm__gemini__large.svg",
        "https://cerebras.ai/img/nav-menu-product.png",
        "https://deepmind.google/img/footer_gemma__light_j46lu5D.max-24x24.svg",
        "https://deepmind.google/img/gemma-ecosystem__hugging-face.svg",
        "https://deepmind.google/img/video_poster_fallback_light.57b61d57842a.jpg",
        "https://cerebras.ai/img/arrow-32x32.png",
    ],
)
def test_logos_icons_banners_and_decorations_are_never_described(repo, skipped):
    kept = "https://cerebras.ai/img/architecture-overview.png"
    describer = Describer({})

    make(repo, [skipped, kept], describer).ingest_url(URL)

    assert describer.calls == [kept]


def test_names_that_merely_contain_nav_are_still_described():
    kept = "https://cerebras.ai/img/canvas-navigation-architecture.png"
    assert not _is_decoration(kept)


def test_names_that_resemble_the_new_filters_are_still_described():
    for kept in (
        "https://cerebras.ai/img/footer-latency-architecture.png",  # not the site footer
        "https://cerebras.ai/img/ecosystem-dataflow-1200x630.png",  # large, a real figure
        "https://cerebras.ai/img/poster-session-results.png",
        "https://cerebras.ai/img/latency-timeline-32x1200.png",  # tall figure, only one side small
        "https://cerebras.ai/img/pipeline-1200x48.png",
    ):
        assert not _is_decoration(kept), kept


def test_an_image_shared_by_several_pages_is_described_and_stored_once(repo):
    img = "https://cerebras.ai/img/wafer.png"
    describer = Describer({img: "Diagram showing a wafer scale engine with xylophonic interconnect"})
    make(repo, [img], describer).ingest_url("https://cerebras.ai/blog/one")

    # a later run (new service, same database) meets the same image on another page
    make(repo, [img], describer).ingest_url("https://cerebras.ai/blog/two")

    assert describer.calls == [img]
    assert [h["content_url"] for h in hits(repo, "xylophonic") if h["is_diagram"]] == [
        "https://cerebras.ai/blog/one"
    ]


def test_size_variants_of_one_image_are_one_image(repo):
    base = "https://cdn.cerebras.ai/img/wafer.png"
    variants = [f"{base}?auto=format&dpr=2&fit=max&q=75&w={w}" for w in (319, 637, 1274)]
    describer = Describer({variants[0]: "Diagram showing a wafer scale engine with xylophonic interconnect"})

    make(repo, variants, describer).ingest_url(URL)

    assert describer.calls == [variants[0]]
    assert len([h for h in hits(repo, "xylophonic") if h["is_diagram"]]) == 1


def test_google_style_size_suffixes_are_one_image(repo):
    a = "https://lh3.googleusercontent.com/AbCdEf=w1440-h810-n-nu"
    b = "https://lh3.googleusercontent.com/AbCdEf=w720-h405-n-nu"
    describer = Describer({a: "Diagram showing a wafer scale engine with xylophonic interconnect"})

    make(repo, [a, b], describer).ingest_url(URL)

    assert describer.calls == [a]


def test_light_and_dark_versions_of_a_figure_are_one_image(repo):
    light = "https://deepmind.google/img/gemma-3__benchmark__gpqa__light_woswz4x.svg"
    dark = "https://deepmind.google/img/gemma-3__benchmark__gpqa__dark_E9uyesI.svg"
    describer = Describer({light: "Chart comparing GPQA scores of xylophonic models across sizes"})

    make(repo, [light, dark], describer).ingest_url(URL)

    assert describer.calls == [light]


def test_different_images_that_differ_in_a_real_query_parameter_are_both_described(repo):
    one = "https://cerebras.ai/render?id=1&w=800"
    two = "https://cerebras.ai/render?id=2&w=800"
    describer = Describer({})

    make(repo, [one, two], describer).ingest_url(URL)

    assert describer.calls == [one, two]


def test_a_page_whose_text_changed_keeps_its_own_diagram(repo):
    img = "https://cerebras.ai/img/wafer.png"
    describer = Describer({img: "Diagram showing a wafer scale engine with xylophonic interconnect"})
    make(repo, [img], describer).ingest_url(URL)

    class Changed(Fetcher):
        def fetch(self, url):
            page = super().fetch(url)
            page.markdown = BODY + " an extra paragraph that changes the content hash"
            return page

    repo_service = IngestionService(
        repo, Changed([img]), Embedder(), resolver=lambda h: ["93.184.216.34"], describer=describer
    )
    assert repo_service.ingest_url(URL).status == "updated"

    assert [h["content_url"] for h in hits(repo, "xylophonic") if h["is_diagram"]] == [URL]


def test_an_image_with_no_usable_description_is_not_paid_for_again_in_the_same_run(repo):
    img = "https://cerebras.ai/img/blank.png"
    describer = Describer({img: "too short"})
    service = make(repo, [img], describer)

    service.ingest_url("https://cerebras.ai/blog/one")
    service.ingest_url("https://cerebras.ai/blog/two")

    assert describer.calls == [img]


def test_the_same_file_name_on_different_hosts_is_two_images(repo):
    one = "https://cerebras.ai/img/architecture.png"
    two = "https://other-cdn.example.com/img/architecture.png"
    describer = Describer({})

    make(repo, [one, two], describer).ingest_url(URL)

    assert describer.calls == [one, two]


def test_only_diagram_chunks_count_as_already_described(repo):
    source = repo.get_or_create_source("cerebras.ai", "Cerebras")
    repo.upsert_document(
        source_id=source["id"], url="https://cerebras.ai/blog/x", title="X", content_hash="h",
        chunks=[{"chunk_text": "plain text", "heading": "H", "embedding": [1.0] + [0.0] * 1023,
                 "image_url": "https://cerebras.ai/img/hero.png"}],
    )

    assert repo.diagram_image_urls() == []


class Gate:
    """Stand-in for the image classifier: says whether an image is worth describing."""

    def __init__(self, verdicts):
        self.verdicts, self.calls = verdicts, Calls()

    def __call__(self, image_url):
        self.calls.append(image_url)
        verdict = self.verdicts.get(image_url, True)
        if isinstance(verdict, Exception):
            raise verdict
        return verdict


def test_an_image_the_gate_rejects_is_never_sent_to_the_describer(repo):
    chart, photo = "https://cerebras.ai/img/chart.png", "https://cerebras.ai/img/team.png"
    describer, gate = Describer({}), Gate({photo: False})

    make(repo, [photo, chart], describer, gate=gate).ingest_url(URL)

    assert gate.calls == [photo, chart]
    assert describer.calls == [chart]


def test_a_rejected_image_is_not_asked_about_again_on_the_next_page(repo):
    photo = "https://cerebras.ai/img/team.png"
    gate = Gate({photo: False})
    service = make(repo, [photo], Describer({}), gate=gate)

    service.ingest_url("https://cerebras.ai/blog/one")
    service.ingest_url("https://cerebras.ai/blog/two")

    assert gate.calls == [photo]


def test_when_the_gate_fails_the_image_is_described_anyway(repo):
    img = "https://cerebras.ai/img/chart.png"
    describer, gate = Describer({}), Gate({img: RuntimeError("classifier down")})

    make(repo, [img], describer, gate=gate).ingest_url(URL)

    assert describer.calls == [img]


def test_the_gate_is_only_asked_about_images_that_passed_the_cheap_checks(repo):
    logo, real = "https://cerebras.ai/img/logo.png", "https://cerebras.ai/img/chart.png"
    gate = Gate({})
    service = make(repo, [logo, real], Describer({real: "Diagram of a wafer with xylophonic links"}), gate=gate)
    service.ingest_url("https://cerebras.ai/blog/one")

    make(repo, [real], Describer({}), gate=gate).ingest_url("https://cerebras.ai/blog/two")  # already stored

    assert gate.calls == [real]


def test_gate_rejections_do_not_use_up_the_ten_description_budget(repo):
    junk = [f"https://cerebras.ai/img/photo-{i}.png" for i in range(15)]
    real = [f"https://cerebras.ai/img/chart-{i}.png" for i in range(10)]
    describer, gate = Describer({}), Gate({u: False for u in junk})

    make(repo, junk + real, describer, gate=gate).ingest_url(URL)

    assert describer.calls == real


def test_gate_calls_for_one_page_run_at_the_same_time(repo):
    images = [f"https://cerebras.ai/img/chart-{i}.png" for i in range(4)]
    barrier = threading.Barrier(4, timeout=5)  # only opens if 4 calls are in flight together

    def gate(url):
        barrier.wait()
        return True

    make(repo, images, Describer({}), gate=gate).ingest_url(URL)

    assert barrier.broken is False  # serial code times out and breaks it (the error itself is swallowed)


def test_descriptions_for_one_page_run_at_the_same_time(repo):
    images = [f"https://cerebras.ai/img/chart-{i}.png" for i in range(4)]
    barrier = threading.Barrier(4, timeout=5)

    class Slow(Describer):
        def describe(self, image_url):
            barrier.wait()
            return "Diagram showing a wafer scale engine with xylophonic interconnect"

    make(repo, images, Slow({})).ingest_url(URL)

    assert barrier.broken is False
    assert len([h for h in hits(repo, "xylophonic") if h["is_diagram"]]) == 4


def test_diagram_chunks_keep_page_order_even_when_a_later_image_finishes_first(repo):
    first, second = "https://cerebras.ai/img/a.png", "https://cerebras.ai/img/b.png"
    second_done = threading.Event()

    class Ordered(Describer):
        def describe(self, image_url):
            if image_url == first:
                second_done.wait(timeout=5)  # the first image finishes last
                return "Diagram of the first figure with xylophonic links"
            second_done.set()
            return "Diagram of the second figure with xylophonic links"

    embedder = Embedder()
    repo.get_or_create_source("cerebras.ai", "Cerebras")
    service = IngestionService(
        repo, Fetcher([first, second]), embedder, resolver=lambda h: ["93.184.216.34"], describer=Ordered({})
    )
    service.ingest_url(URL)

    diagrams = [t for t in embedder.texts if "diagram:" in t]
    assert "first figure" in diagrams[0] and "second figure" in diagrams[1]


def test_the_ten_description_budget_holds_when_images_run_in_parallel(repo):
    images = [f"https://cerebras.ai/img/chart-{i}.png" for i in range(25)]
    describer = Describer({})

    make(repo, images, describer).ingest_url(URL)

    assert len(describer.calls) == 10


def test_failed_descriptions_still_count_against_the_ten_call_budget(repo):
    images = [f"https://cerebras.ai/img/chart-{i}.png" for i in range(25)]
    describer = Describer({u: RuntimeError("llamaparse down") for u in images})

    make(repo, images, describer).ingest_url(URL)

    assert len(describer.calls) == 10  # a flaky provider must not turn one page into 25 paid calls


def test_a_failed_description_is_retried_on_the_next_page(repo):
    img = "https://cerebras.ai/img/wafer.png"
    describer = Describer({img: RuntimeError("llamaparse timed out")})
    service = make(repo, [img], describer)

    service.ingest_url("https://cerebras.ai/blog/one")
    service.ingest_url("https://cerebras.ai/blog/two")

    assert describer.calls == [img, img]


def test_skipped_decorations_do_not_use_up_the_ten_image_budget(repo):
    logos = [f"https://cerebras.ai/img/logo-{i}.png" for i in range(12)]
    real = [f"https://cerebras.ai/img/diagram-{i}.png" for i in range(10)]
    describer = Describer({})

    make(repo, logos + real, describer).ingest_url(URL)

    assert describer.calls == real


def test_only_the_file_path_decides_not_the_host_or_query_string(repo):
    host = "https://logos.cerebras.ai/img/wafer-diagram.png"
    query = "https://cerebras.ai/img/wafer-diagram.png?utm_source=banner&icon=1"
    describer = Describer({})

    make(repo, [host, query], describer, resolver=lambda h: ["93.184.216.34"]).ingest_url(URL)

    assert describer.calls == [host, query]
