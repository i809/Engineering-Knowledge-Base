"""DiscoveryService: find article URLs for a source via feed, sitemap, then search."""

import pytest
from src.services.ingestion.discovery import DiscoveryError, DiscoveryService

RSS = """<?xml version="1.0"?><rss><channel>
<item><link>https://cerebras.ai/blog/one</link></item>
<item><link>https://cerebras.ai/blog/two</link></item>
<item><link>https://elsewhere.com/x</link></item>
</channel></rss>"""

ATOM = """<feed xmlns="http://www.w3.org/2005/Atom">
<entry><link rel="alternate" href="https://cerebras.ai/blog/atom-one"/></entry></feed>"""

SITEMAP = """<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
<url><loc>https://cerebras.ai/blog/s1</loc></url>
<url><loc>https://cerebras.ai/blog/s2</loc></url></urlset>"""

SITEMAP_INDEX = """<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
<sitemap><loc>https://cerebras.ai/sitemap-blog.xml</loc></sitemap></sitemapindex>"""


class Web:
    """Pages by URL; anything else is a 404 (None)."""

    def __init__(self, pages):
        self.pages, self.requested = dict(pages), []

    def __call__(self, url):
        self.requested.append(url)
        return self.pages.get(url)


def service(pages=None, searchers=(), **kw):
    web = Web(pages or {})
    return DiscoveryService(get_text=web, searchers=list(searchers), **kw), web


def test_an_rss_feed_gives_article_urls_on_the_source_domain_only():
    svc, _ = service({"https://cerebras.ai/feed.xml": RSS})

    urls = svc.discover("cerebras.ai", feed_url="https://cerebras.ai/feed.xml")

    assert urls == ["https://cerebras.ai/blog/one", "https://cerebras.ai/blog/two"]


def test_an_atom_feed_works_too():
    svc, _ = service({"https://cerebras.ai/atom": ATOM})

    assert svc.discover("cerebras.ai", feed_url="https://cerebras.ai/atom") == [
        "https://cerebras.ai/blog/atom-one"
    ]


def test_without_a_feed_the_sitemap_listed_in_robots_txt_is_used_following_indexes():
    svc, _ = service(
        {
            "https://cerebras.ai/robots.txt": "User-agent: *\nSitemap: https://cerebras.ai/sitemap.xml\n",
            "https://cerebras.ai/sitemap.xml": SITEMAP_INDEX,
            "https://cerebras.ai/sitemap-blog.xml": SITEMAP,
        }
    )

    assert svc.discover("cerebras.ai") == ["https://cerebras.ai/blog/s1", "https://cerebras.ai/blog/s2"]


def test_default_sitemap_location_is_tried_when_robots_txt_has_none():
    svc, _ = service({"https://cerebras.ai/sitemap.xml": SITEMAP})

    assert svc.discover("cerebras.ai") == ["https://cerebras.ai/blog/s1", "https://cerebras.ai/blog/s2"]


def test_search_is_the_last_resort_and_its_results_are_filtered_to_the_domain():
    calls = []

    def searcher(query):
        calls.append(query)
        return ["https://cerebras.ai/blog/found", "https://other.com/nope"]

    svc, _ = service({}, searchers=[searcher])

    assert svc.discover("cerebras.ai") == ["https://cerebras.ai/blog/found"]
    assert "cerebras.ai" in calls[0]


def test_a_failing_searcher_falls_through_to_the_next_one():
    def broken(query):
        raise RuntimeError("quota")

    svc, _ = service({}, searchers=[broken, lambda q: ["https://cerebras.ai/blog/exa"]])

    assert svc.discover("cerebras.ai") == ["https://cerebras.ai/blog/exa"]


def test_nothing_found_anywhere_is_an_error_not_an_empty_success():
    svc, _ = service({}, searchers=[lambda q: []])

    with pytest.raises(DiscoveryError):
        svc.discover("cerebras.ai")


def test_urls_disallowed_by_robots_txt_are_dropped():
    svc, _ = service(
        {
            "https://cerebras.ai/robots.txt": "User-agent: *\nDisallow: /blog/private\n",
            "https://cerebras.ai/sitemap.xml": SITEMAP.replace("/blog/s2", "/blog/private/s2"),
        }
    )

    assert svc.discover("cerebras.ai") == ["https://cerebras.ai/blog/s1"]


def test_robots_rules_for_other_agents_do_not_apply():
    svc, _ = service(
        {
            "https://cerebras.ai/robots.txt": "User-agent: badbot\nDisallow: /\n",
            "https://cerebras.ai/sitemap.xml": SITEMAP,
        }
    )

    assert len(svc.discover("cerebras.ai")) == 2


def test_the_limit_caps_how_many_urls_come_back():
    svc, _ = service({"https://cerebras.ai/sitemap.xml": SITEMAP}, limit=1)

    assert svc.discover("cerebras.ai") == ["https://cerebras.ai/blog/s1"]


def test_a_broken_feed_falls_through_to_the_sitemap():
    svc, _ = service(
        {"https://cerebras.ai/feed": "<rss><oops", "https://cerebras.ai/sitemap.xml": SITEMAP}
    )

    assert len(svc.discover("cerebras.ai", feed_url="https://cerebras.ai/feed")) == 2


def test_duplicate_urls_are_returned_once_in_first_seen_order():
    dup = RSS.replace("/blog/two", "/blog/one")
    svc, _ = service({"https://cerebras.ai/f": dup})

    assert svc.discover("cerebras.ai", feed_url="https://cerebras.ai/f") == ["https://cerebras.ai/blog/one"]


def test_atom_links_that_are_not_alternates_are_ignored():
    atom = ATOM.replace(
        "<entry>",
        '<link rel="self" href="https://cerebras.ai/atom"/><entry>'
        '<link rel="enclosure" href="https://cerebras.ai/blog/file.mp3"/>',
    )
    svc, _ = service({"https://cerebras.ai/atom": atom})

    assert svc.discover("cerebras.ai", feed_url="https://cerebras.ai/atom") == [
        "https://cerebras.ai/blog/atom-one"
    ]


def test_crawl4ai_is_the_last_step_and_only_runs_when_nothing_else_found_urls():
    calls = []

    def crawler(domain):
        calls.append(domain)
        return ["https://cerebras.ai/blog/crawled", "https://other.com/x"]

    svc, _ = service({}, searchers=[lambda q: []], crawlers=[crawler])

    assert svc.discover("cerebras.ai") == ["https://cerebras.ai/blog/crawled"]
    assert calls == ["cerebras.ai"]


def test_the_crawler_is_not_touched_when_the_feed_already_has_urls():
    def crawler(domain):
        raise AssertionError("crawler must not run")

    svc, _ = service({"https://cerebras.ai/feed": RSS}, crawlers=[crawler])

    assert len(svc.discover("cerebras.ai", feed_url="https://cerebras.ai/feed")) == 2


def test_a_failing_crawler_is_the_same_as_finding_nothing():
    def broken(domain):
        raise RuntimeError("crawl4ai is down")

    svc, _ = service({}, searchers=[lambda q: []], crawlers=[broken])

    with pytest.raises(DiscoveryError):
        svc.discover("cerebras.ai")
