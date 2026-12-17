"""Crawl4AI adapters: cloud API first (scrape/scan), local container fallback (POST /crawl).

The cloud API is a different product from the self-hosted container. Tools live at
`https://api.crawl4ai.com/tools/<id>` and take `Authorization: Bearer <key>`:
`scrape` returns one page as Markdown, `scan` returns the site's URLs as rows.
Neither does OCR; Crawl4AI stays the last-resort fetcher.
"""

import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from src.services.ingestion.fetch_chain import ProviderError
from src.services.ingestion.service import FetchedPage
from src.services.ingestion.tinyfish import _retry_after

CLOUD_URL = "https://api.crawl4ai.com"
RATE_LIMIT_RETRY_SECONDS = 10.0  # the free plan allows 2 concurrent calls; wait, then try once

_HEADING = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


def _title_from_markdown(markdown: str, url: str) -> str:
    """The cloud scrape reply has no title field: use the first heading, else the host."""
    match = _HEADING.search(markdown)
    if match:
        return match.group(1).strip()
    return urlparse(url).hostname or url


class _CloudClient:
    """POST a tool with the API key and turn its error envelope into a ProviderError."""

    def __init__(self, api_key: str, base_url: str = CLOUD_URL, timeout_seconds: float = 120.0):
        self._base = base_url.rstrip("/")
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(timeout_seconds, connect=15.0),
        )

    def post(self, tool: str, body: Dict[str, Any]) -> Dict[str, Any]:
        try:
            response = self._client.post(f"{self._base}/tools/{tool}", json=body)
        except httpx.HTTPError as exc:
            raise ProviderError(f"crawl4ai cloud unreachable: {exc}") from exc
        if response.status_code != 200:
            raise self._error(tool, response)
        return response.json()

    @staticmethod
    def _error(tool: str, response: httpx.Response) -> ProviderError:
        """Cloud errors share one shape: {error, message, failure{reason, retry, retry_after_s}}."""
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        failure = payload.get("failure") or {}
        reason = failure.get("reason") or payload.get("error") or f"HTTP {response.status_code}"
        message = payload.get("message") or ""
        detail = f"crawl4ai cloud {tool} failed ({reason})" + (f": {message[:200]}" if message else "")
        retry_after = failure.get("retry_after_s") or _retry_after(response)
        if response.status_code == 429 or reason == "rate_limited":
            return ProviderError(detail, retry_after=float(retry_after or RATE_LIMIT_RETRY_SECONDS))
        return ProviderError(detail)


class Crawl4AICloudFetcher:
    """Fetch one page through the cloud `scrape` tool."""

    def __init__(self, api_key: str, base_url: str = CLOUD_URL, timeout_seconds: float = 120.0):
        self._client = _CloudClient(api_key, base_url, timeout_seconds)

    def __call__(self, url: str) -> FetchedPage:
        data = self._client.post("scrape", {"url": url}).get("data") or {}
        markdown = (data.get("markdown") or "").strip()
        if not markdown:
            raise ProviderError("crawl4ai cloud returned an empty page")
        final_url = data.get("final_url") or url
        return FetchedPage(
            url=url,
            final_url=final_url,
            title=_title_from_markdown(markdown, final_url),
            markdown=markdown,
        )


class Crawl4AICloudDiscovery:
    """Last-resort discovery through the cloud `scan` tool: every URL it knows for the site."""

    def __init__(
        self,
        api_key: str,
        base_url: str = CLOUD_URL,
        timeout_seconds: float = 120.0,
        max_urls: int = 200,
    ):
        self._client = _CloudClient(api_key, base_url, timeout_seconds)
        self._max_urls = max_urls

    def __call__(self, domain: str) -> List[str]:
        rows = self._client.post("scan", {"domain": domain, "max_urls": self._max_urls}).get("rows") or []
        return [row["url"] for row in rows if isinstance(row, dict) and row.get("url")]


class Crawl4AIFetcher:
    """Self-hosted container: POST /crawl. No OCR, last-resort fetcher."""

    def __init__(
        self, base_url: str, token: Optional[str] = None, timeout_seconds: float = 120.0
    ):
        self._url = base_url.rstrip("/") + "/crawl"
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._client = httpx.Client(headers=headers, timeout=httpx.Timeout(timeout_seconds, connect=15.0))

    def __call__(self, url: str) -> FetchedPage:
        try:
            response = self._client.post(self._url, json={"urls": [url]})
        except httpx.HTTPError as exc:
            raise ProviderError(f"crawl4ai unreachable: {exc}") from exc
        if response.status_code == 429:
            raise ProviderError("crawl4ai rate limited (429)", retry_after=_retry_after(response))
        if response.status_code != 200:
            raise ProviderError(f"crawl4ai returned HTTP {response.status_code}")

        results = response.json().get("results") or []
        if not results or not results[0].get("success"):
            reason = results[0].get("error_message") if results else "no result"
            raise ProviderError(f"crawl4ai could not crawl the page: {reason}")
        result = results[0]
        markdown = result.get("markdown")
        if isinstance(markdown, dict):  # newer versions return raw/fit variants
            markdown = markdown.get("raw_markdown") or markdown.get("fit_markdown")
        text = (markdown or "").strip()
        if not text:
            raise ProviderError("crawl4ai returned an empty page")
        return FetchedPage(
            url=url,
            final_url=result.get("redirected_url") or url,
            title=(result.get("metadata") or {}).get("title") or "",
            markdown=text,
        )


class Crawl4AIDiscovery:
    """Local fallback discovery: crawl the site root and return the links it contains."""

    def __init__(
        self, base_url: str, token: Optional[str] = None, timeout_seconds: float = 120.0
    ):
        self._url = base_url.rstrip("/") + "/crawl"
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._client = httpx.Client(headers=headers, timeout=httpx.Timeout(timeout_seconds, connect=15.0))

    def __call__(self, domain: str) -> List[str]:
        try:
            response = self._client.post(self._url, json={"urls": [f"https://{domain}/"]})
        except httpx.HTTPError as exc:
            raise ProviderError(f"crawl4ai unreachable: {exc}") from exc
        if response.status_code != 200:
            raise ProviderError(f"crawl4ai returned HTTP {response.status_code}")

        results = response.json().get("results") or []
        if not results or not results[0].get("success"):
            reason = results[0].get("error_message") if results else "no result"
            raise ProviderError(f"crawl4ai could not crawl the site: {reason}")

        links = results[0].get("links") or {}
        items = [link for group in links.values() for link in group] if isinstance(links, dict) else links
        return [item.get("href") for item in items if isinstance(item, dict) and item.get("href")]
