"""TinyFish Fetch adapter (https://docs.tinyfish.ai/fetch-api/reference)."""

from datetime import datetime
from typing import Optional

import httpx
from src.services.ingestion.fetch_chain import ProviderError
from src.services.ingestion.service import FetchedPage

DEFAULT_URL = "https://api.fetch.tinyfish.ai"
DEFAULT_RETRY_AFTER = 5.0  # seconds, when a 429 does not say how long to wait


def _parse_date(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


class TinyFishFetcher:
    def __init__(self, api_key: str, base_url: str = DEFAULT_URL, timeout_seconds: float = 150.0):
        self._base_url = base_url
        self._client = httpx.Client(
            headers={"X-API-Key": api_key}, timeout=httpx.Timeout(timeout_seconds, connect=15.0)
        )

    def __call__(self, url: str) -> FetchedPage:
        try:
            response = self._client.post(
                self._base_url, json={"urls": [url], "format": "markdown", "image_links": True}
            )
        except httpx.HTTPError as exc:
            raise ProviderError(f"tinyfish unreachable: {exc}") from exc

        if response.status_code == 429:
            raise ProviderError("tinyfish rate limited (429)", retry_after=_retry_after(response))
        if response.status_code != 200:
            raise ProviderError(f"tinyfish returned HTTP {response.status_code}")

        body = response.json()
        if not body.get("results"):
            raise ProviderError(f"tinyfish could not fetch the page: {body.get('errors')}")
        result = body["results"][0]
        text = (result.get("text") or "").strip()
        if not text:
            raise ProviderError("tinyfish returned an empty page")
        return FetchedPage(
            url=url,
            final_url=result.get("final_url") or url,
            title=result.get("title") or "",
            markdown=text,
            published_date=_parse_date(result.get("published_date")),
            authors=[result["author"]] if result.get("author") else None,
            image_links=result.get("image_links") or [],
        )


def _retry_after(response: httpx.Response) -> float:
    try:
        seconds = float(response.headers.get("Retry-After", ""))
    except ValueError:
        return DEFAULT_RETRY_AFTER
    return seconds if seconds > 0 else DEFAULT_RETRY_AFTER
