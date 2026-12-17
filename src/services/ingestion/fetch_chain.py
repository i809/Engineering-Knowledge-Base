"""Fetch fallback chain: try each provider in order until one returns a page."""

import logging
from typing import Callable, List, Optional, Tuple

from src.services.ingestion.service import FetchedPage, FetchError

logger = logging.getLogger(__name__)


class ProviderError(RuntimeError):
    """One fetch provider could not return the page.

    `retry_after` (seconds) marks a rate limit: the chain waits, then tries once more.
    """

    def __init__(self, message: str, retry_after: Optional[float] = None):
        super().__init__(message)
        self.retry_after = retry_after


class FallbackFetcher:
    def __init__(
        self,
        providers: List[Tuple[str, Callable[[str], FetchedPage]]],
        sleep: Callable[[float], None] = lambda s: None,
    ):
        self._providers = providers
        self._sleep = sleep

    @property
    def provider_names(self) -> List[str]:
        return [name for name, _ in self._providers]

    def fetch(self, url: str) -> FetchedPage:
        failures = []
        for name, provider in self._providers:
            try:
                return self._call(provider, url)
            except ProviderError as exc:
                logger.warning("fetch provider %s failed for %s: %s", name, url, exc)
                failures.append(f"{name}: {exc}")
        raise FetchError(f"all fetch providers failed for {url} ({'; '.join(failures)})")

    def _call(self, provider: Callable[[str], FetchedPage], url: str) -> FetchedPage:
        try:
            return provider(url)
        except ProviderError as exc:
            if exc.retry_after is None:
                raise
            self._sleep(exc.retry_after)
            return provider(url)
