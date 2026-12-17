"""Knowledge repository: sources, documents, chunks, and hybrid search over them.

Every public call runs in its own short-lived session, so one repository instance is
safe to share across requests and threads. Search never returns chunks from disabled
sources.
"""

import functools
import logging
import threading
import uuid
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from src.models.knowledge import Chunk, Document, Feedback, Job, Source

logger = logging.getLogger(__name__)


@dataclass
class JobRecord:
    id: str
    type: str
    source_domain: Optional[str]
    feed_url: Optional[str]
    payload: Optional[Dict[str, Any]]
    created: bool = True  # False when enqueue returned an already-active job


def _with_session(method: Callable) -> Callable:
    """Open a fresh session for the call (reusing it for nested calls), then close it."""

    @functools.wraps(method)
    def wrapper(self: "KnowledgeRepository", *args: Any, **kwargs: Any) -> Any:
        if getattr(self._local, "session", None) is not None:
            return method(self, *args, **kwargs)
        with self._session_factory() as session:
            self._local.session = session
            try:
                return method(self, *args, **kwargs)
            finally:
                self._local.session = None

    return wrapper


class KnowledgeRepository:
    def __init__(self, session_factory: Callable[[], AbstractContextManager[Session]]):
        """session_factory: callable returning a session context manager (database.get_session)."""
        self._session_factory = session_factory
        self._local = threading.local()

    @property
    def session(self) -> Session:
        session = getattr(self._local, "session", None)
        if session is None:
            raise RuntimeError("KnowledgeRepository session used outside a repository call")
        return session

    # ------------------------------------------------------------------ sources

    @_with_session
    def get_or_create_source(
        self, domain: str, name: Optional[str] = None, feed_url: Optional[str] = None
    ) -> Dict[str, Any]:
        source = self.session.execute(select(Source).where(Source.domain == domain)).scalar_one_or_none()
        if source is None:
            source = Source(domain=domain, name=name or domain, feed_url=feed_url)
            self.session.add(source)
            self.session.commit()
        return self._source_dict(source)

    @_with_session
    def find_source_for_host(self, host: str) -> Optional[Dict[str, Any]]:
        """The source whose domain equals `host` or is a parent of it (longest match wins)."""
        best: Optional[Source] = None
        for source in self.session.execute(select(Source)).scalars():
            if host == source.domain or host.endswith("." + source.domain):
                if best is None or len(source.domain) > len(best.domain):
                    best = source
        return self._source_dict(best) if best else None

    @_with_session
    def diagram_image_urls(self, exclude_document_url: Optional[str] = None) -> List[str]:
        """Image URLs that already have a stored diagram chunk, except those of one page.

        The page being re-ingested is excluded: its old chunks are about to be replaced,
        so its own images must be described again, not skipped.
        """
        query = select(Chunk.image_url).join(Document, Document.id == Chunk.document_id).where(
            Chunk.is_diagram.is_(True), Chunk.image_url.is_not(None)
        )
        if exclude_document_url:
            query = query.where(Document.url != exclude_document_url)
        return list(self.session.execute(query).scalars())

    @_with_session
    def set_source_enabled(self, domain: str, enabled: bool) -> bool:
        source = self.session.execute(select(Source).where(Source.domain == domain)).scalar_one_or_none()
        if source is None:
            return False
        source.enabled = enabled
        self.session.commit()
        return True

    @_with_session
    def delete_source(self, domain: str) -> bool:
        """Permanent delete: cascades to documents and chunks."""
        source = self.session.execute(select(Source).where(Source.domain == domain)).scalar_one_or_none()
        if source is None:
            return False
        self.session.delete(source)
        self.session.commit()
        return True

    @_with_session
    def list_sources(self) -> List[Dict[str, Any]]:
        """Name, domain, enabled, document count, active job, last run, last error."""
        doc_count = (
            select(Document.source_id, func.count(Document.id).label("n"))
            .group_by(Document.source_id)
            .subquery()
        )
        active_job = (
            select(Job.source_id, Job.status.label("job_status"))
            .where(Job.status.in_(("queued", "running")))
            .subquery()
        )
        rows = self.session.execute(
            select(Source, func.coalesce(doc_count.c.n, 0), active_job.c.job_status)
            .outerjoin(doc_count, doc_count.c.source_id == Source.id)
            .outerjoin(active_job, active_job.c.source_id == Source.id)
            .order_by(Source.name)
        )
        return [
            {**self._source_dict(s), "document_count": int(n), "active_job": job_status}
            for s, n, job_status in rows
        ]

    @_with_session
    def corpus_version(self) -> str:
        """Token that changes when any source, its enabled state, or any document changes.

        Cached answers are keyed on this, so adding, removing or re-ingesting a
        source cannot serve an answer built on the old corpus.
        """
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        row = self.session.execute(
            select(
                select(func.count(Source.id)).scalar_subquery(),
                select(func.count(Source.id)).where(Source.enabled.is_(True)).scalar_subquery(),
                select(func.count(Document.id)).scalar_subquery(),
                select(func.coalesce(func.max(Document.updated_at), epoch)).scalar_subquery(),
            )
        ).one()
        sources, enabled, documents, latest = row
        return f"{sources}:{enabled}:{documents}:{latest.isoformat()}"

    @staticmethod
    def _source_dict(s: Source) -> Dict[str, Any]:
        return {
            "id": str(s.id),
            "name": s.name,
            "domain": s.domain,
            "feed_url": s.feed_url,
            "enabled": s.enabled,
            "status": s.status,
            "last_run_at": s.last_run_at,
            "last_error": s.last_error,
        }

    # ---------------------------------------------------------------- documents

    @_with_session
    def get_content_hash(self, url: str) -> Optional[str]:
        """Hash of the stored page, or None. Lets ingestion skip embedding unchanged pages."""
        return self.session.execute(
            select(Document.content_hash).where(Document.url == url)
        ).scalar_one_or_none()

    @_with_session
    def list_document_urls(self, enabled_only: bool = True) -> List[str]:
        """Every stored document URL; used to check that cited sources exist."""
        query = select(Document.url)
        if enabled_only:
            query = query.join(Source, Source.id == Document.source_id).where(Source.enabled.is_(True))
        return list(self.session.execute(query).scalars())

    @_with_session
    def get_document(self, url: str) -> Optional[Dict[str, Any]]:
        """A stored document and its chunks in order, or None if unknown or disabled."""
        doc = self.session.execute(
            select(Document)
            .join(Source, Document.source_id == Source.id)
            .where(Document.url == url, Source.enabled.is_(True))
        ).scalar_one_or_none()
        if doc is None:
            return None
        source = self.session.execute(select(Source).where(Source.id == doc.source_id)).scalar_one()
        chunks = list(
            self.session.execute(
                select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.chunk_index)
            ).scalars()
        )
        return {
            "url": doc.url,
            "title": doc.title,
            "source_domain": source.domain,
            "content_type": doc.content_type,
            "authors": doc.authors or [],
            "published_date": doc.published_date,
            "chunks": [
                {
                    "heading": c.heading,
                    "text": c.chunk_text,
                    "is_diagram": c.is_diagram,
                    "image_url": c.image_url,
                }
                for c in chunks
            ],
        }

    @_with_session
    def upsert_document(
        self,
        source_id: str,
        url: str,
        title: str,
        content_hash: str,
        chunks: List[Dict[str, Any]],
        content_type: str = "blog",
        authors: Optional[List[str]] = None,
        published_date: Optional[datetime] = None,
    ) -> str:
        """Insert or refresh a page. Returns 'created', 'updated' or 'unchanged'.

        Unchanged content (same hash) is skipped; changed content replaces all chunks
        in one transaction. Each chunk dict: chunk_text, heading, embedding, and
        optionally is_diagram, image_url, machine_generated, chunk_metadata.
        """
        doc = self.session.execute(select(Document).where(Document.url == url)).scalar_one_or_none()
        if doc is not None and doc.content_hash == content_hash:
            return "unchanged"

        status = "updated" if doc is not None else "created"
        try:
            if doc is None:
                doc = Document(source_id=source_id, url=url)
                self.session.add(doc)
            else:
                doc.chunks.clear()
                self.session.flush()
            doc.title = title
            doc.content_hash = content_hash
            doc.content_type = content_type
            doc.authors = authors
            doc.published_date = published_date
            for i, c in enumerate(chunks):
                doc.chunks.append(
                    Chunk(
                        chunk_index=i,
                        chunk_text=c["chunk_text"],
                        heading=c.get("heading"),
                        embedding=c.get("embedding"),
                        is_diagram=c.get("is_diagram", False),
                        image_url=c.get("image_url"),
                        machine_generated=c.get("machine_generated", False),
                        chunk_metadata=c.get("chunk_metadata"),
                    )
                )
            self.session.commit()
        except Exception:
            self.session.rollback()
            raise
        return status

    # ------------------------------------------------------------------- search

    def _hits_stmt(self, *score_cols):
        return (
            select(Chunk, Document, Source, *score_cols)
            .join(Document, Chunk.document_id == Document.id)
            .join(Source, Document.source_id == Source.id)
            .where(Source.enabled.is_(True))
        )

    @staticmethod
    def _filters(stmt, source_domain: Optional[str], content_type: Optional[str]):
        if source_domain:
            stmt = stmt.where(Source.domain == source_domain)
        if content_type:
            stmt = stmt.where(Document.content_type == content_type)
        return stmt

    @staticmethod
    def _hit(chunk: Chunk, doc: Document, source: Source, score: float) -> Dict[str, Any]:
        return {
            "id": str(chunk.id),
            "chunk_text": chunk.chunk_text,
            "heading": chunk.heading,
            "title": doc.title,
            "source_domain": source.domain,
            "content_url": doc.url,
            "content_type": doc.content_type,
            "authors": doc.authors,
            "published_date": doc.published_date,
            "chunk_metadata": chunk.chunk_metadata,
            "is_diagram": chunk.is_diagram,
            "image_url": chunk.image_url,
            "machine_generated": chunk.machine_generated,
            "score": score,
        }

    @_with_session
    def search_bm25(
        self,
        query: str,
        top_k: int = 10,
        source_domain: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """BM25 keyword search (ParadeDB pg_search).

        `|||` matches any query token against the index's tokenizer (English stemming),
        so free-form user text never hits a query-parser syntax error.
        """
        rank = func.pdb.score(Chunk.id)
        stmt = self._hits_stmt(rank.label("score")).where(
            or_(Chunk.chunk_text.op("|||")(query), Chunk.heading.op("|||")(query))
        )
        stmt = self._filters(stmt, source_domain, content_type).order_by(rank.desc()).limit(top_k)
        return [
            {**self._hit(c, d, s, float(score)), "bm25_score": float(score)}
            for c, d, s, score in self.session.execute(stmt)
        ]

    @_with_session
    def search_vector(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        source_domain: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Nearest neighbours by cosine distance (pgvector HNSW); score = 1 - distance."""
        dist = Chunk.embedding.cosine_distance(query_embedding)
        stmt = self._hits_stmt(dist.label("distance")).where(Chunk.embedding.isnot(None))
        stmt = self._filters(stmt, source_domain, content_type).order_by(dist).limit(top_k)
        return [
            {**self._hit(c, d, s, 1.0 - float(distance)), "vector_score": 1.0 - float(distance)}
            for c, d, s, distance in self.session.execute(stmt)
        ]

    @_with_session
    def search_hybrid(
        self,
        query: str,
        query_embedding: List[float],
        top_k: int = 10,
        source_domain: Optional[str] = None,
        content_type: Optional[str] = None,
        rrf_k: float = 60.0,
    ) -> List[Dict[str, Any]]:
        """BM25 + vector, merged with Reciprocal Rank Fusion."""
        pool = max(top_k * 2, 20)
        bm25 = self.search_bm25(query, pool, source_domain, content_type)
        vector = self.search_vector(query_embedding, pool, source_domain, content_type)
        return self._rrf_fuse(bm25, vector, rrf_k=rrf_k, top_k=top_k)

    @staticmethod
    def _rrf_fuse(
        bm25_results: List[Dict[str, Any]],
        vector_results: List[Dict[str, Any]],
        rrf_k: float = 60.0,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        fused: Dict[str, Dict[str, Any]] = {}
        for results in (bm25_results, vector_results):
            for rank, hit in enumerate(results, start=1):
                entry = fused.setdefault(hit["id"], {**hit, "rrf_score": 0.0})
                entry["rrf_score"] += 1.0 / (rrf_k + rank)
                for key in ("bm25_score", "vector_score"):
                    if key in hit:
                        entry[key] = hit[key]
        ranked = sorted(fused.values(), key=lambda h: h["rrf_score"], reverse=True)
        return ranked[:top_k]

    # ------------------------------------------------------------------- stats

    @_with_session
    def get_all_sources(self) -> List[Dict[str, Any]]:
        """Per-source summary: content types, chunk counts, latest document date."""
        rows = self.session.execute(
            select(
                Source.domain,
                Document.content_type,
                func.count(Chunk.id),
                func.max(Document.published_date),
            )
            .join(Document, Document.source_id == Source.id)
            .join(Chunk, Chunk.document_id == Document.id)
            .where(Source.enabled.is_(True))
            .group_by(Source.domain, Document.content_type)
            .order_by(Source.domain)
        )
        return [
            {"source_domain": d, "content_type": t, "chunk_count": int(n), "latest_date": latest}
            for d, t, n, latest in rows
        ]

    @_with_session
    def mark_source_run(self, domain: str, error: Optional[str] = None) -> None:
        source = self.session.execute(select(Source).where(Source.domain == domain)).scalar_one_or_none()
        if source is None:
            return
        source.last_run_at = datetime.now(timezone.utc)
        source.last_error = error
        source.status = "error" if error else "idle"
        self.session.commit()

    # --------------------------------------------------------------------- jobs

    def _job_record(self, job: Job, created: bool = True) -> JobRecord:
        source = self.session.get(Source, job.source_id) if job.source_id else None
        return JobRecord(
            id=str(job.id),
            type=job.type,
            source_domain=source.domain if source else None,
            feed_url=source.feed_url if source else None,
            payload=job.payload,
            created=created,
        )

    @_with_session
    def enqueue_job(
        self, type: str, source_domain: Optional[str] = None, payload: Optional[Dict[str, Any]] = None
    ) -> JobRecord:
        """Queue work. A source with a queued/running job gets that job back (created=False)."""
        source_id = None
        if source_domain is not None:
            source = self.session.execute(select(Source).where(Source.domain == source_domain)).scalar_one()
            source_id = source.id
        job = Job(type=type, source_id=source_id, payload=payload)
        self.session.add(job)
        try:
            self.session.commit()
        except IntegrityError:
            self.session.rollback()
            active = self.session.execute(
                select(Job).where(Job.source_id == source_id, Job.status.in_(("queued", "running")))
            ).scalar_one()
            return self._job_record(active, created=False)
        return self._job_record(job)

    @_with_session
    def claim_next_job(self) -> Optional[JobRecord]:
        """Oldest queued job, marked running. Safe with several workers (SKIP LOCKED)."""
        job = self.session.execute(
            select(Job).where(Job.status == "queued").order_by(Job.created_at).limit(1).with_for_update(skip_locked=True)
        ).scalar_one_or_none()
        if job is None:
            return None
        job.status, job.started_at, job.attempts = "running", datetime.now(timezone.utc), job.attempts + 1
        self.session.commit()
        return self._job_record(job)

    @_with_session
    def list_jobs(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Most recent jobs first, with the domain they belong to."""
        rows = self.session.execute(
            select(Job, Source.domain)
            .outerjoin(Source, Source.id == Job.source_id)
            .order_by(Job.created_at.desc())
            .limit(limit)
        )
        return [
            {
                "id": str(job.id),
                "type": job.type,
                "status": job.status,
                "source_domain": domain,
                "attempts": job.attempts,
                "error": job.error,
            }
            for job, domain in rows
        ]

    @_with_session
    def finish_job(self, job_id: str, error: Optional[str] = None) -> None:
        job = self.session.get(Job, uuid.UUID(job_id))
        job.status = "failed" if error else "done"
        job.error, job.finished_at = error, datetime.now(timezone.utc)
        self.session.commit()

    # ----------------------------------------------------------------- feedback

    @_with_session
    def add_feedback(
        self,
        *,
        score: float,
        trace_id: Optional[str] = None,
        comment: Optional[str] = None,
        question: Optional[str] = None,
        answer: Optional[str] = None,
        sources: Optional[List[str]] = None,
        interface: str = "api",
    ) -> Dict[str, Any]:
        """Store one rating; negative rows become candidates for the evaluation set."""
        row = Feedback(
            score=float(score),
            trace_id=trace_id,
            comment=comment,
            question=question,
            answer=answer,
            sources=sources,
            interface=interface,
        )
        self.session.add(row)
        self.session.commit()
        self.session.refresh(row)
        return {
            "id": str(row.id),
            "trace_id": row.trace_id,
            "score": row.score,
            "comment": row.comment,
            "question": row.question,
            "answer": row.answer,
            "sources": row.sources,
            "interface": row.interface,
            "created_at": row.created_at,
        }

    @_with_session
    def list_feedback(
        self, limit: int = 50, max_score: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Newest first; `max_score` selects the failures worth turning into tasks."""
        query = select(Feedback).order_by(Feedback.created_at.desc()).limit(limit)
        if max_score is not None:
            query = query.where(Feedback.score <= max_score)
        rows = self.session.execute(query).scalars()
        return [
            {
                "id": str(row.id),
                "trace_id": row.trace_id,
                "score": row.score,
                "comment": row.comment,
                "question": row.question,
                "answer": row.answer,
                "sources": row.sources,
                "interface": row.interface,
                "created_at": row.created_at,
            }
            for row in rows
        ]
