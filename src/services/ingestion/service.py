"""Ingestion: fetch a page, chunk it, embed the chunks, store them."""

import hashlib
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse

from src.services.ingestion.chunker import HeadingChunker
from src.services.ingestion.safety import UnsafeUrl, check_public_url, in_domain
from src.services.modal_models.client import ModalUnavailableError

logger = logging.getLogger(__name__)

MANUAL_SOURCE = "manual"
MAX_IMAGES_PER_PAGE = 10
# Images that decorate a page rather than explain it: logos, icons, banners, avatars, sprites,
# trackers. Matched on the file path only, so a query string or host never decides.
_DECORATION = re.compile(
    r"(logo|icon|banner|avatar|favicon|sprite|spinner|pixel|badge|/nav[_-]"
    r"|video[_-]poster|poster[_-]fallback|ecosystem__)"
)
_PIXEL_SIZE = re.compile(r"(\d+)x(\d+)")  # e.g. max-24x24 in a file name
MAX_ICON_PIXELS = 64

# Query parameters that only change how big or how compressed an image is.
_SIZE_PARAMS = frozenset(
    {"w", "h", "width", "height", "dpr", "q", "quality", "fit", "auto", "format", "fm", "crop", "resize", "size"}
)
_PATH_SIZE_SUFFIX = re.compile(r"=[wsh]\d+(?:-[a-z0-9]+)*$", re.I)  # Google style: ...=w1440-h810-n-nu
_THEME_VARIANT = re.compile(r"[_-]{1,2}(?:light|dark)(?:_[A-Za-z0-9]+)?(?=\.|$)", re.I)
_DECORATION_EXTENSIONS = (".ico", ".gif")
MIN_DESCRIPTION_CHARS = 20
IMAGE_WORKERS = 4  # images gated and described at the same time


class FetchError(RuntimeError):
    """Every fetch provider failed for this URL."""


@dataclass
class FetchedPage:
    url: str
    final_url: str
    title: str
    markdown: str
    published_date: Optional[datetime] = None
    authors: Optional[List[str]] = None
    image_links: List[str] = field(default_factory=list)


@dataclass
class IngestResult:
    status: str  # created | updated | unchanged | deferred | rejected | failed
    url: str
    chunks: int = 0
    error: Optional[str] = None


class IngestionService:
    def __init__(self, repo, fetcher, embedder, chunker: Optional[HeadingChunker] = None,
                 resolver: Optional[Callable[[str], List[str]]] = None, describer=None,
                 gate: Optional[Callable[[str], bool]] = None, image_workers: int = IMAGE_WORKERS):
        self._repo = repo
        self._fetcher = fetcher
        self._embedder = embedder
        self._chunker = chunker or HeadingChunker()
        self._resolver = resolver
        self._describer = describer
        self._gate = gate  # image URL -> is it worth describing? None means everything is
        self._image_workers = max(1, image_workers)
        self._unusable: set = set()  # image keys not worth paying for again this run

    def _check(self, url: str, approved_domain: Optional[str]) -> None:
        host = check_public_url(url, self._resolver)
        if approved_domain and not in_domain(host, approved_domain):
            raise UnsafeUrl(f"{host} is outside the approved domain {approved_domain}")

    def ingest_url(self, url: str, approved_domain: Optional[str] = None) -> IngestResult:
        try:
            self._check(url, approved_domain)
        except UnsafeUrl as exc:
            return IngestResult(status="rejected", url=url, error=str(exc))

        try:
            page = self._fetcher.fetch(url)
        except FetchError as exc:
            return IngestResult(status="failed", url=url, error=str(exc))
        try:
            self._check(page.final_url, approved_domain)  # a redirect must not escape either
        except UnsafeUrl as exc:
            return IngestResult(status="rejected", url=url, error=str(exc))
        content_hash = hashlib.sha256(page.markdown.encode()).hexdigest()
        if self._repo.get_content_hash(url) == content_hash:
            return IngestResult(status="unchanged", url=url)  # no GPU time for unchanged pages

        chunks = self._chunker.chunk(page.markdown, title=page.title)
        diagrams = self._describe_images(page, url)
        try:
            vectors = self._embedder.embed_passages([c.text for c in chunks] + [d["chunk_text"] for d in diagrams])
        except ModalUnavailableError as exc:
            # Modal is cold or down: store nothing, so the job can retry later. Never fall
            # back to another model, because vectors from different models must not mix.
            logger.warning("Embedding unavailable, deferring %s: %s", url, exc)
            return IngestResult(status="deferred", url=url, error=str(exc))
        host = urlparse(page.final_url).hostname
        # A direct URL belongs to the source that owns its domain, else to the built-in
        # 'manual' source. Sources are created on purpose, never per stray domain.
        source = self._repo.find_source_for_host(host) or self._repo.get_or_create_source(
            MANUAL_SOURCE, "Manually added pages"
        )
        status = self._repo.upsert_document(
            source_id=source["id"],
            url=url,
            title=page.title,
            content_hash=content_hash,
            chunks=[
                {"chunk_text": c.text, "heading": c.heading, "embedding": v}
                for c, v in zip(chunks, vectors)
            ]
            + [{**d, "embedding": v} for d, v in zip(diagrams, vectors[len(chunks):])],
            content_type=classify_content_type(page.final_url),
            authors=page.authors,
            published_date=page.published_date,
        )
        return IngestResult(status=status, url=url, chunks=len(chunks))

    def _describe_images(self, page: "FetchedPage", page_url: str) -> List[dict]:
        """Diagram chunks for the page's new images. A failing image is skipped, never fatal.

        An image counts once: its other sizes and its light/dark twin are the same image,
        and one already stored for another page is not described or stored again.
        Images are handled a few at a time; paid description calls stay capped per page.
        """
        if self._describer is None:
            return []
        seen = {image_key(u) for u in self._repo.diagram_image_urls(exclude_document_url=page_url)}
        seen |= self._unusable
        candidates = []
        for image_url in page.image_links:
            key = image_key(image_url)
            if key in seen or _is_decoration(image_url):
                continue
            seen.add(key)
            candidates.append((image_url, key))

        diagrams, budget, position = [], MAX_IMAGES_PER_PAGE, 0
        with ThreadPoolExecutor(max_workers=self._image_workers) as pool:
            while budget > 0 and position < len(candidates):
                wave = candidates[position : position + min(self._image_workers, budget)]
                position += len(wave)
                outcomes = list(pool.map(lambda c: self._process_image(c[0]), wave))  # keeps page order
                for (image_url, key), (state, description) in zip(wave, outcomes):
                    if state in ("rejected", "short"):
                        self._unusable.add(key)  # do not pay for it again this run
                    if state in ("described", "short", "failed"):
                        budget -= 1
                    if state == "described":
                        diagrams.append(
                            {
                                "chunk_text": f"{page.title} - diagram: {description}",
                                "heading": "Diagram",
                                "is_diagram": True,
                                "image_url": image_url,
                                "machine_generated": True,
                            }
                        )
        return diagrams

    def _process_image(self, image_url: str) -> Tuple[str, str]:
        """(state, description) for one image: unsafe | rejected | failed | short | described.

        Runs in a worker thread, so it only reads shared state and never writes it.
        """
        try:
            self._check(image_url, None)  # before anything downloads it, the gate included
        except UnsafeUrl:
            return "unsafe", ""
        if self._gate is not None:
            try:
                if not self._gate(image_url):
                    return "rejected", ""
            except Exception as exc:  # noqa: BLE001 - a broken classifier must not stop ingestion
                logger.warning("Image gate failed for %s, describing it anyway: %s", image_url, exc)
        try:
            description = (self._describer.describe(image_url) or "").strip()
        except Exception as exc:  # noqa: BLE001 - diagrams are a bonus on top of the text
            logger.warning("Could not describe %s: %s", image_url, exc)
            return "failed", ""
        if len(description) < MIN_DESCRIPTION_CHARS:
            return "short", ""
        return "described", description

    def ingest_urls(self, urls: List[str], approved_domain: Optional[str] = None) -> List[IngestResult]:
        """Ingest many pages; whatever goes wrong with one is contained and reported."""
        results = []
        for url in urls:
            try:
                results.append(self.ingest_url(url, approved_domain))
            except Exception as exc:  # noqa: BLE001 - one bad page must not stop the batch
                logger.exception("Unexpected failure ingesting %s", url)
                results.append(IngestResult(status="failed", url=url, error=str(exc)))
        return results


def classify_content_type(url: str) -> str:
    """blog | documentation | research, from the address alone (cheap and predictable)."""
    parsed = urlparse(url)
    host, segments = (parsed.hostname or "").lower(), [p for p in parsed.path.lower().split("/") if p]
    if host.startswith(("docs.", "documentation.")) or {"docs", "documentation"} & set(segments):
        return "documentation"
    if {"research", "papers", "paper", "publications"} & set(segments):
        return "research"
    return "blog"


def image_key(image_url: str) -> str:
    """Identity of an image: the same figure at another size or theme gets the same key."""
    parsed = urlparse(image_url)
    path = _THEME_VARIANT.sub("", _PATH_SIZE_SUFFIX.sub("", parsed.path))
    query = sorted(
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k.lower() not in _SIZE_PARAMS
    )
    return f"{(parsed.hostname or '').lower()}{path}?{urlencode(query)}"


def _is_decoration(image_url: str) -> bool:
    path = urlparse(image_url).path.lower()
    if path.endswith(_DECORATION_EXTENSIONS) or _DECORATION.search(path):
        return True
    return any(
        int(w) <= MAX_ICON_PIXELS and int(h) <= MAX_ICON_PIXELS for w, h in _PIXEL_SIZE.findall(path)
    )
