"""Find article URLs for a source: feed, then sitemap, then search providers."""

import logging
import xml.etree.ElementTree as ET
from typing import Callable, List, Optional
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

from src.services.ingestion.safety import in_domain

logger = logging.getLogger(__name__)

MAX_SITEMAP_FILES = 20
USER_AGENT = "KnowledgeBot"


class DiscoveryError(RuntimeError):
    """No URLs could be found for the source by any method."""


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse(xml_text: str) -> Optional[ET.Element]:
    try:
        return ET.fromstring(xml_text)
    except ET.ParseError:
        return None


class DiscoveryService:
    def __init__(
        self,
        get_text: Callable[[str], Optional[str]],
        searchers: List[Callable[[str], List[str]]],
        crawlers: Optional[List[Callable[[str], List[str]]]] = None,
        limit: int = 200,
    ):
        """get_text(url) -> body or None (404/unreachable); searcher(query) -> urls.

        crawlers(domain) -> urls are the last resort, for sites where feed, sitemap
        and search all miss content.
        """
        self._get = get_text
        self._searchers = searchers
        self._crawlers = crawlers or []
        self._limit = limit

    def discover(self, domain: str, feed_url: Optional[str] = None) -> List[str]:
        robots = RobotFileParser()
        robots.parse((self._get(f"https://{domain}/robots.txt") or "").splitlines())
        for method in (
            lambda: self._from_feed(feed_url) if feed_url else [],
            lambda: self._from_sitemaps(domain),
            lambda: self._from_search(domain),
            lambda: self._from_crawl(domain),
        ):
            urls = [u for u in self._clean(method(), domain) if robots.can_fetch(USER_AGENT, u)]
            if urls:
                return urls[: self._limit]
        raise DiscoveryError(f"no URLs found for {domain}")

    @staticmethod
    def _clean(urls: List[str], domain: str) -> List[str]:
        seen = dict.fromkeys(
            u for u in urls
            if urlparse(u).scheme in ("http", "https") and in_domain(urlparse(u).hostname or "", domain)
        )
        return list(seen)

    def _from_feed(self, feed_url: str) -> List[str]:
        root = self._parse_url(feed_url)
        if root is None:
            return []
        urls = []
        for el in root.iter():
            if _local(el.tag) == "link":
                href = el.get("href") or (el.text or "").strip()
                if href and el.get("rel", "alternate") == "alternate":
                    urls.append(href)
        return urls

    def _from_sitemaps(self, domain: str) -> List[str]:
        robots = self._get(f"https://{domain}/robots.txt") or ""
        queue = [
            line.split(":", 1)[1].strip()
            for line in robots.splitlines()
            if line.lower().startswith("sitemap:")
        ] or [f"https://{domain}/sitemap.xml"]
        urls: List[str] = []
        fetched = 0
        while queue and fetched < MAX_SITEMAP_FILES:
            root = self._parse_url(queue.pop(0))
            fetched += 1
            if root is None:
                continue
            locs = [(el.text or "").strip() for el in root.iter() if _local(el.tag) == "loc"]
            (queue if _local(root.tag) == "sitemapindex" else urls).extend(locs)
        return urls

    def _from_search(self, domain: str) -> List[str]:
        for searcher in self._searchers:
            try:
                urls = searcher(f"site:{domain} blog engineering")
            except Exception as exc:  # noqa: BLE001 - a dead provider hands over to the next
                logger.warning("search provider failed for %s: %s", domain, exc)
                continue
            if self._clean(urls, domain):
                return urls
        return []

    def _from_crawl(self, domain: str) -> List[str]:
        for crawler in self._crawlers:
            try:
                urls = crawler(domain)
            except Exception as exc:  # noqa: BLE001 - a dead crawler means "found nothing"
                logger.warning("crawler failed for %s: %s", domain, exc)
                continue
            if self._clean(urls, domain):
                return urls
        return []

    def _parse_url(self, url: str) -> Optional[ET.Element]:
        text = self._get(url)
        return _parse(text) if text else None
