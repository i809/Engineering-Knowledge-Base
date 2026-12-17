"""Build the ingestion stack from settings. A provider without credentials is skipped."""

import time
from typing import List, Optional

from src.config import IngestionSettings, Settings
from src.services.ingestion.crawl4ai import (
    Crawl4AICloudDiscovery,
    Crawl4AICloudFetcher,
    Crawl4AIDiscovery,
    Crawl4AIFetcher,
)
from src.services.ingestion.discovery import DiscoveryService
from src.services.ingestion.fetch_chain import FallbackFetcher
from src.services.ingestion.image_gate import ImageGate, LlamaClassifyGate
from src.services.ingestion.jobs import JobWorker
from src.services.ingestion.llamaparse import LlamaParseDescriber
from src.services.ingestion.parallel import ParallelFetcher
from src.services.ingestion.safety import UnsafeUrl, check_public_url
from src.services.ingestion.search_providers import ExaSearcher, TinyFishSearcher
from src.services.ingestion.service import IngestionService
from src.services.ingestion.tinyfish import TinyFishFetcher


class NoFetchProviderError(RuntimeError):
    """Nothing is configured to fetch pages."""


def make_fetcher(cfg: IngestionSettings) -> FallbackFetcher:
    providers = []
    if cfg.tinyfish_api_key:
        providers.append(("tinyfish", TinyFishFetcher(cfg.tinyfish_api_key)))
    if cfg.parallel_api_key:
        providers.append(("parallel", ParallelFetcher(cfg.parallel_api_key)))
    if cfg.crawl4ai_api_key:
        providers.append(
            ("crawl4ai-cloud", Crawl4AICloudFetcher(cfg.crawl4ai_api_key, cfg.crawl4ai_cloud_url))
        )
    if cfg.crawl4ai_url:
        providers.append(("crawl4ai-local", Crawl4AIFetcher(cfg.crawl4ai_url, cfg.crawl4ai_token or None)))
    if not providers:
        raise NoFetchProviderError(
            "No fetch provider configured: set INGESTION__TINYFISH_API_KEY, "
            "INGESTION__PARALLEL_API_KEY, INGESTION__CRAWL4AI_API_KEY or INGESTION__CRAWL4AI_URL"
        )
    return FallbackFetcher(providers, sleep=time.sleep)


def make_searchers(cfg: IngestionSettings) -> list:
    searchers = []
    if cfg.tinyfish_api_key:
        searchers.append(TinyFishSearcher(cfg.tinyfish_api_key))
    if cfg.exa_api_key:
        searchers.append(ExaSearcher(cfg.exa_api_key))
    return searchers


def make_crawlers(cfg: IngestionSettings) -> list:
    """Last-resort discovery: the cloud plan first, then the local container."""
    crawlers = []
    if cfg.crawl4ai_api_key:
        crawlers.append(
            Crawl4AICloudDiscovery(cfg.crawl4ai_api_key, cfg.crawl4ai_cloud_url, max_urls=cfg.max_urls_per_source)
        )
    if cfg.crawl4ai_url:
        crawlers.append(Crawl4AIDiscovery(cfg.crawl4ai_url, cfg.crawl4ai_token or None))
    return crawlers


def make_image_gate(cfg: IngestionSettings) -> Optional[ImageGate]:
    """Skip images that are not diagrams before paying to describe them."""
    if not (cfg.llamaparse_api_key and cfg.image_gate_enabled):
        return None
    return ImageGate(classify=LlamaClassifyGate(cfg.llamaparse_api_key))


def make_describer(cfg: IngestionSettings) -> Optional[LlamaParseDescriber]:
    return LlamaParseDescriber(cfg.llamaparse_api_key) if cfg.llamaparse_api_key else None


MAX_REDIRECTS = 3


def _http_transport(url: str):
    """One GET without following redirects: (status, redirect location, body)."""
    import httpx

    response = httpx.get(url, timeout=20.0, follow_redirects=False)
    return response.status_code, response.headers.get("location"), response.text


def make_web_getter(transport=_http_transport, resolver=None):
    """Plain-text getter for robots.txt, feeds and sitemaps.

    Every hop (including redirects) must resolve to public addresses only.
    """
    from urllib.parse import urljoin

    def get(url: str) -> Optional[str]:
        for _ in range(MAX_REDIRECTS + 1):
            try:
                check_public_url(url, resolver)
                status, location, body = transport(url)
            except UnsafeUrl:
                return None
            except Exception:  # noqa: BLE001 - unreachable means "not there"
                return None
            if status in (301, 302, 303, 307, 308) and location:
                url = urljoin(url, location)
                continue
            return body if status == 200 else None
        return None

    return get


def make_job_worker(settings: Settings, repo, embedder, tracer=None) -> JobWorker:
    cfg = settings.ingestion
    fetcher = make_fetcher(cfg)
    service = IngestionService(repo, fetcher, embedder, describer=make_describer(cfg), gate=make_image_gate(cfg))
    discovery = DiscoveryService(
        make_web_getter(), make_searchers(cfg), crawlers=make_crawlers(cfg), limit=cfg.max_urls_per_source
    )
    return JobWorker(repo, service, discovery, tracer=tracer)
