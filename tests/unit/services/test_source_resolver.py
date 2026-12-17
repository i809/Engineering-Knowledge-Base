"""Resolve a company name to the domain of its own site, using search results."""

import pytest
from src.services.ingestion.resolver import ResolveError, resolve_domain


def searcher(urls):
    return lambda query: urls


def test_the_domain_that_appears_most_in_results_wins_ignoring_subdomain_and_www():
    urls = [
        "https://news.example.com/deepmind",
        "https://www.deepmind.google/blog/a",
        "https://deepmind.google/discover/b",
        "https://blog.deepmind.google/c",
    ]

    assert resolve_domain("Google DeepMind", [searcher(urls)]) == "deepmind.google"


def test_aggregator_and_social_sites_are_never_the_answer():
    urls = [
        "https://en.wikipedia.org/wiki/DeepMind",
        "https://en.wikipedia.org/wiki/Other",
        "https://www.linkedin.com/company/deepmind",
        "https://github.com/deepmind",
        "https://deepmind.google/",
    ]

    assert resolve_domain("DeepMind", [searcher(urls)]) == "deepmind.google"


def test_two_part_public_suffixes_keep_the_registrable_domain():
    urls = ["https://www.acme.co.uk/blog", "https://shop.acme.co.uk/x"]

    assert resolve_domain("Acme", [searcher(urls)]) == "acme.co.uk"


def test_the_next_provider_is_used_when_the_first_fails_or_is_empty():
    def broken(query):
        raise RuntimeError("quota")

    assert resolve_domain("Cerebras", [broken, searcher([]), searcher(["https://cerebras.ai/blog"])]) == "cerebras.ai"


def test_no_usable_result_is_an_error():
    with pytest.raises(ResolveError):
        resolve_domain("Nobody", [searcher(["https://en.wikipedia.org/wiki/X"])])
