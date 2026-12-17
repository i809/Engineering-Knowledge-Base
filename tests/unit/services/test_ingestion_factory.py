"""The factory builds provider chains from settings; a provider without credentials is skipped."""

import pytest
from src.config import IngestionSettings
from src.services.ingestion.factory import NoFetchProviderError, make_describer, make_fetcher, make_searchers
from src.services.ingestion.llamaparse import LlamaParseDescriber
from src.services.ingestion.search_providers import ExaSearcher, TinyFishSearcher


def cfg(**kw):
    return IngestionSettings(_env_file=None, **kw)


def test_fetch_order_is_tinyfish_then_parallel_then_crawl4ai_cloud_then_local():
    fetcher = make_fetcher(
        cfg(
            tinyfish_api_key="a",
            parallel_api_key="b",
            crawl4ai_api_key="c",
            crawl4ai_url="http://c4ai:11235",
        )
    )

    assert fetcher.provider_names == ["tinyfish", "parallel", "crawl4ai-cloud", "crawl4ai-local"]


def test_the_cloud_plan_is_used_before_the_local_container():
    assert make_fetcher(cfg(crawl4ai_api_key="c")).provider_names == ["crawl4ai-cloud"]
    assert make_fetcher(cfg(crawl4ai_url="http://c4ai:11235")).provider_names == ["crawl4ai-local"]


def test_unconfigured_providers_are_skipped_but_order_is_kept():
    assert make_fetcher(cfg(parallel_api_key="b", crawl4ai_url="http://c4ai:11235")).provider_names == [
        "parallel",
        "crawl4ai-local",
    ]


def test_no_fetch_provider_at_all_is_a_clear_error():
    with pytest.raises(NoFetchProviderError, match="INGESTION__TINYFISH_API_KEY"):
        make_fetcher(cfg())


def test_search_order_is_tinyfish_then_exa_and_may_be_empty():
    searchers = make_searchers(cfg(tinyfish_api_key="a", exa_api_key="b"))
    assert [type(s) for s in searchers] == [TinyFishSearcher, ExaSearcher]
    assert make_searchers(cfg()) == []


def test_crawl4ai_discovery_exists_only_when_crawl4ai_is_configured():
    from src.services.ingestion.crawl4ai import Crawl4AICloudDiscovery, Crawl4AIDiscovery
    from src.services.ingestion.factory import make_crawlers

    assert make_crawlers(cfg()) == []
    assert [type(c) for c in make_crawlers(cfg(crawl4ai_api_key="k"))] == [Crawl4AICloudDiscovery]
    assert [type(c) for c in make_crawlers(cfg(crawl4ai_url="http://c4ai:11235"))] == [Crawl4AIDiscovery]
    assert [type(c) for c in make_crawlers(cfg(crawl4ai_api_key="k", crawl4ai_url="http://c4ai:11235"))] == [
        Crawl4AICloudDiscovery,
        Crawl4AIDiscovery,
    ]


def test_diagrams_are_only_described_when_llamaparse_is_configured():
    assert make_describer(cfg()) is None
    assert isinstance(make_describer(cfg(llamaparse_api_key="k")), LlamaParseDescriber)


def test_the_image_gate_exists_only_with_a_describer_and_can_be_switched_off():
    from src.services.ingestion.factory import make_image_gate
    from src.services.ingestion.image_gate import ImageGate

    assert make_image_gate(cfg()) is None  # nothing to describe with, nothing to gate
    assert isinstance(make_image_gate(cfg(llamaparse_api_key="k")), ImageGate)
    assert make_image_gate(cfg(llamaparse_api_key="k", image_gate_enabled=False)) is None


def test_the_plain_web_getter_refuses_private_addresses_and_unsafe_redirects():
    from src.services.ingestion.factory import make_web_getter

    seen = []

    def transport(url):
        seen.append(url)
        if url == "https://a.com/robots.txt":
            return 302, "http://10.0.0.5/secret", ""
        if url == "https://good.com/robots.txt":
            return 200, None, "User-agent: *"
        return 404, None, ""

    def resolver(host):
        return ["10.0.0.5"] if host in ("10.0.0.5", "internal.corp") else ["93.184.216.34"]

    get = make_web_getter(transport=transport, resolver=resolver)

    assert get("https://good.com/robots.txt") == "User-agent: *"
    assert get("https://internal.corp/robots.txt") is None  # never requested
    assert get("https://a.com/robots.txt") is None  # redirect into the private range
    assert "https://internal.corp/robots.txt" not in seen and "http://10.0.0.5/secret" not in seen


def test_the_web_getter_follows_public_redirects_but_not_forever():
    from src.services.ingestion.factory import make_web_getter

    calls = []

    def transport(url):
        calls.append(url)
        if url == "https://a.com/robots.txt":
            return 301, "https://www.a.com/robots.txt", ""
        if url == "https://www.a.com/robots.txt":
            return 200, None, "ok"
        if url == "https://missing.com/x":
            return 404, None, "not found page"
        return 302, url + "x", ""  # redirect loop

    get = make_web_getter(transport=transport, resolver=lambda h: ["93.184.216.34"])

    assert get("https://a.com/robots.txt") == "ok"
    assert get("https://missing.com/x") is None
    calls.clear()
    assert get("https://loop.com/r") is None
    assert len(calls) <= 4
