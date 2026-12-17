"""Parallel Extract adapter (https://docs.parallel.ai/api-reference/extract/extract)."""

import httpx
from src.services.ingestion.fetch_chain import ProviderError
from src.services.ingestion.service import FetchedPage
from src.services.ingestion.tinyfish import _parse_date, _retry_after

DEFAULT_URL = "https://api.parallel.ai"


class ParallelFetcher:
    def __init__(self, api_key: str, base_url: str = DEFAULT_URL, timeout_seconds: float = 60.0):
        self._url = base_url.rstrip("/") + "/v1/extract"
        self._client = httpx.Client(
            headers={"x-api-key": api_key}, timeout=httpx.Timeout(timeout_seconds, connect=15.0)
        )

    def __call__(self, url: str) -> FetchedPage:
        try:
            response = self._client.post(
                self._url, json={"urls": [url], "advanced_settings": {"full_content": True}}
            )
        except httpx.HTTPError as exc:
            raise ProviderError(f"parallel unreachable: {exc}") from exc
        if response.status_code == 429:
            raise ProviderError("parallel rate limited (429)", retry_after=_retry_after(response))
        if response.status_code != 200:
            raise ProviderError(f"parallel returned HTTP {response.status_code}")

        body = response.json()
        if not body.get("results"):
            raise ProviderError(f"parallel could not extract the page: {body.get('errors')}")
        result = body["results"][0]
        text = (result.get("full_content") or "").strip()
        if not text:
            raise ProviderError("parallel returned an empty page")
        return FetchedPage(
            url=url,
            final_url=url,
            title=result.get("title") or "",
            markdown=text,
            published_date=_parse_date(result.get("publish_date")),
        )
