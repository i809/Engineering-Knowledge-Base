"""SourceManager: adding sources by URL or by name, and queueing everything for a run."""

import pytest
from src.services.ingestion.manager import SourceManager
from src.services.ingestion.resolver import ResolveError

pytestmark = pytest.mark.usefixtures("repo")


def manager(repo, urls=()):
    return SourceManager(repo, searchers=[lambda q: list(urls)])


def test_adding_by_url_creates_the_source_and_queues_the_page_and_a_source_run(repo):
    result = manager(repo).add_by_url("https://www.cerebras.ai/blog/some-post")

    assert result.domain == "cerebras.ai"
    assert [s["domain"] for s in repo.list_sources()] == ["cerebras.ai"]
    first, second = repo.claim_next_job(), repo.claim_next_job()
    assert (first.type, first.payload) == ("ingest_url", {"url": "https://www.cerebras.ai/blog/some-post"})
    assert (second.type, second.source_domain) == ("ingest_source", "cerebras.ai")


def test_adding_by_name_resolves_the_company_site_and_queues_a_source_run(repo):
    urls = ["https://deepmind.google/", "https://en.wikipedia.org/wiki/DeepMind", "https://deepmind.google/blog"]

    result = manager(repo, urls).add_by_name("Google DeepMind")

    assert result.domain == "deepmind.google"
    source = repo.list_sources()[0]
    assert (source["domain"], source["name"]) == ("deepmind.google", "Google DeepMind")
    assert repo.claim_next_job().source_domain == "deepmind.google"


def test_adding_by_name_when_no_site_is_found_changes_nothing(repo):
    with pytest.raises(ResolveError):
        manager(repo, ["https://en.wikipedia.org/wiki/X"]).add_by_name("Nobody")

    assert repo.list_sources() == [] and repo.claim_next_job() is None


def test_adding_the_same_source_twice_neither_duplicates_it_nor_its_job(repo):
    m = manager(repo)
    m.add_by_url("https://cerebras.ai/blog/a")
    again = m.add_by_url("https://cerebras.ai/blog/a")

    assert len(repo.list_sources()) == 1
    assert again.queued is False  # the source already had an active run


def test_a_disabled_source_is_not_queued_by_a_scheduled_run(repo):
    repo.get_or_create_source("a.com")
    repo.get_or_create_source("b.com")
    repo.set_source_enabled("b.com", False)

    queued = manager(repo).enqueue_all_enabled()

    assert queued == ["a.com"]
    assert repo.claim_next_job().source_domain == "a.com" and repo.claim_next_job() is None


def test_a_scheduled_run_skips_sources_that_already_have_an_active_job(repo):
    repo.get_or_create_source("a.com")
    m = manager(repo)
    m.enqueue_all_enabled()

    assert m.enqueue_all_enabled() == []


def test_the_corpus_version_changes_when_sources_or_their_state_change(repo):
    before = repo.corpus_version()

    repo.get_or_create_source("a.com")
    added = repo.corpus_version()
    assert added != before

    repo.set_source_enabled("a.com", False)
    assert repo.corpus_version() != added

    repo.delete_source("a.com")
    assert repo.corpus_version() == before


def test_sources_listing_shows_the_active_job_and_the_last_error(repo):
    manager(repo).add_by_url("https://cerebras.ai/blog/a")

    row = repo.list_sources()[0]
    assert row["active_job"] == "queued"

    repo.mark_source_run("cerebras.ai", "embedding deferred: Modal down")
    row = repo.list_sources()[0]
    assert row["status"] == "error"
    assert "deferred" in row["last_error"]
    assert row["last_run_at"] is not None
