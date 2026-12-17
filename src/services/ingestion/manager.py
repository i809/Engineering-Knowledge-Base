"""Adding sources (by URL or by company name) and queueing runs."""

from dataclasses import dataclass
from typing import Callable, List, Optional
from urllib.parse import urlparse

from src.services.ingestion.resolver import registrable_domain, resolve_domain


@dataclass
class AddResult:
    domain: str
    queued: bool  # False when the source already had an active run


class SourceManager:
    def __init__(self, repo, searchers: List[Callable[[str], List[str]]]):
        self._repo = repo
        self._searchers = searchers

    def add_by_url(self, url: str) -> AddResult:
        """Register the site the URL belongs to; ingest that page and discover the rest."""
        domain = registrable_domain(urlparse(url).hostname or "")
        self._repo.get_or_create_source(domain)
        self._repo.enqueue_job("ingest_url", payload={"url": url})
        job = self._repo.enqueue_job("ingest_source", source_domain=domain)
        return AddResult(domain, queued=job.created)

    def resolve_name(self, name: str) -> str:
        """Find the company's own site without storing anything (for a confirmation step)."""
        return resolve_domain(name, self._searchers)

    def add_domain(self, domain: str, name: Optional[str] = None) -> AddResult:
        """Register an already resolved domain and queue its discovery run."""
        self._repo.get_or_create_source(domain, name)
        job = self._repo.enqueue_job("ingest_source", source_domain=domain)
        return AddResult(domain, queued=job.created)

    def add_by_name(self, name: str) -> AddResult:
        return self.add_domain(self.resolve_name(name), name)

    def enqueue_all_enabled(self) -> List[str]:
        """Queue a run for every enabled source that is not already being processed."""
        queued = []
        for source in self._repo.list_sources():
            if source["enabled"] and self._repo.enqueue_job("ingest_source", source_domain=source["domain"]).created:
                queued.append(source["domain"])
        return queued
