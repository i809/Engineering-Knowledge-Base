"""Phase 3 check, offline: add Cerebras by URL and DeepMind by name, run twice, no duplicates.

Real database, manager, jobs, chunker, safety checks and search; the network (fetch,
search, discovery, embeddings) is faked. The live version needs provider keys and Modal.
"""

import pytest
from src.services.ingestion.cli import drain
from src.services.ingestion.jobs import JobWorker
from src.services.ingestion.manager import SourceManager
from src.services.ingestion.service import FetchedPage, IngestionService

pytestmark = pytest.mark.usefixtures("repo")

ARTICLES = {
    "https://cerebras.ai/blog/wafer": "waferscale",
    "https://cerebras.ai/blog/inference": "speculative",
    "https://deepmind.google/blog/alpha": "alphafoldish",
}


def body(marker):
    return f"## Section\n\n{marker} " + " ".join(f"w{i}" for i in range(230))


class Fetcher:
    def __init__(self):
        self.calls = []

    def fetch(self, url):
        self.calls.append(url)
        return FetchedPage(url=url, final_url=url, title=f"Post {url[-5:]}", markdown=body(ARTICLES[url]))


class Embedder:
    def embed_passages(self, texts):
        return [[1.0] + [0.0] * 1023 for _ in texts]


class Discovery:
    def discover(self, domain, feed_url=None):
        return [u for u in ARTICLES if domain in u]


def test_add_by_url_then_by_name_ingest_everything_once_even_when_run_twice(repo):
    fetcher = Fetcher()
    service = IngestionService(repo, fetcher, Embedder(), resolver=lambda h: ["93.184.216.34"])
    worker = JobWorker(repo, service, Discovery())
    manager = SourceManager(
        repo, searchers=[lambda q: ["https://deepmind.google/", "https://en.wikipedia.org/wiki/DeepMind"]]
    )

    manager.add_by_url("https://cerebras.ai/blog/wafer")
    manager.add_by_name("Google DeepMind")
    first = drain(worker, 10)

    assert {o.status for o in first} == {"done"}
    sources = {s["domain"]: s for s in repo.list_sources()}
    assert sources["cerebras.ai"]["document_count"] == 2
    assert sources["deepmind.google"]["document_count"] == 1
    assert "manual" not in sources

    manager.enqueue_all_enabled()
    second = drain(worker, 10)

    assert [o.counts for o in second] == [{"unchanged": 2}, {"unchanged": 1}]
    assert sum(s["document_count"] for s in repo.list_sources()) == 3
    assert len(repo.search_bm25("alphafoldish", 10)) == 1  # no duplicate chunks either
    assert repo.search_bm25("waferscale", 10)[0]["source_domain"] == "cerebras.ai"
