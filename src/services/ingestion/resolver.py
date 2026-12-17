"""Resolve a company name to the domain of its own site."""

import logging
from collections import Counter
from typing import Callable, List
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Sites that talk about companies but are never the company's own site.
EXCLUDED = {
    "wikipedia.org", "linkedin.com", "github.com", "twitter.com", "x.com", "facebook.com",
    "youtube.com", "reddit.com", "medium.com", "crunchbase.com", "glassdoor.com", "instagram.com",
    "news.ycombinator.com", "bloomberg.com", "techcrunch.com", "forbes.com",
}
TWO_PART_SUFFIXES = {"co.uk", "org.uk", "ac.uk", "com.au", "co.jp", "co.in", "com.br"}


class ResolveError(RuntimeError):
    """No company site could be identified."""


def registrable_domain(host: str) -> str:
    parts = host.lower().split(".")
    keep = 3 if ".".join(parts[-2:]) in TWO_PART_SUFFIXES else 2
    return ".".join(parts[-keep:])


def resolve_domain(name: str, searchers: List[Callable[[str], List[str]]]) -> str:
    for searcher in searchers:
        try:
            urls = searcher(f"{name} official website engineering blog")
        except Exception as exc:  # noqa: BLE001 - a dead provider hands over to the next
            logger.warning("search provider failed resolving %s: %s", name, exc)
            continue
        domains = Counter(
            registrable_domain(host)
            for host in (urlparse(u).hostname for u in urls)
            if host
        )
        for domain in [d for d in domains if d in EXCLUDED]:
            del domains[domain]
        if domains:
            return domains.most_common(1)[0][0]
    raise ResolveError(f"could not find a website for {name!r}")
