"""Web search adapters used by discovery as the last resort: TinyFish Search, then Exa."""

from typing import List

import httpx

TINYFISH_URL = "https://api.search.tinyfish.ai"
EXA_URL = "https://api.exa.ai"


class SearchProviderError(RuntimeError):
    """A search provider failed; discovery moves on to the next one."""


def _urls(response: httpx.Response, name: str) -> List[str]:
    if response.status_code != 200:
        raise SearchProviderError(f"{name} returned HTTP {response.status_code}")
    return [r["url"] for r in response.json().get("results", []) if r.get("url")]


class TinyFishSearcher:
    def __init__(self, api_key: str, base_url: str = TINYFISH_URL, timeout_seconds: float = 30.0):
        self._base_url = base_url
        self._client = httpx.Client(headers={"X-API-Key": api_key}, timeout=timeout_seconds)

    def __call__(self, query: str) -> List[str]:
        try:
            return _urls(self._client.get(self._base_url, params={"query": query}), "tinyfish search")
        except httpx.HTTPError as exc:
            raise SearchProviderError(f"tinyfish search unreachable: {exc}") from exc


class ExaSearcher:
    def __init__(self, api_key: str, base_url: str = EXA_URL, timeout_seconds: float = 30.0):
        self._url = base_url.rstrip("/") + "/search"
        self._client = httpx.Client(headers={"x-api-key": api_key}, timeout=timeout_seconds)

    def __call__(self, query: str) -> List[str]:
        try:
            return _urls(self._client.post(self._url, json={"query": query, "numResults": 25}), "exa")
        except httpx.HTTPError as exc:
            raise SearchProviderError(f"exa unreachable: {exc}") from exc
