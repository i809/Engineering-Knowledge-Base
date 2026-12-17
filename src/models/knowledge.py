"""Knowledge base schema: sources -> documents -> chunks, plus ingestion jobs.

The schema is owned by Alembic migrations (alembic/versions). Keep this file and
the migration in step.
"""

import uuid
from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from src.db.interfaces.postgresql import Base

EMBEDDING_DIM = 1024  # Qwen3-Embedding-4B truncated; change only with a re-embed migration


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _ts(**kw):
    return Column(DateTime(timezone=True), **kw)


class Source(Base):
    """A company or site we index (e.g. cerebras.ai)."""

    __tablename__ = "sources"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String, nullable=False)
    domain = Column(String, nullable=False, unique=True)
    feed_url = Column(String, nullable=True)
    enabled = Column(Boolean, nullable=False, default=True, server_default="true")
    status = Column(String, nullable=False, default="idle", server_default="idle")
    last_run_at = _ts(nullable=True)
    last_error = Column(Text, nullable=True)
    created_at = _ts(nullable=False, default=_now)

    documents = relationship("Document", back_populates="source", cascade="all, delete-orphan")


class Document(Base):
    """One fetched page. `content_hash` lets us skip unchanged pages."""

    __tablename__ = "documents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source_id = Column(UUID(as_uuid=True), ForeignKey("sources.id", ondelete="CASCADE"), nullable=False)
    url = Column(String, nullable=False, unique=True)
    title = Column(String, nullable=False, default="")
    authors = Column(JSON, nullable=True)
    published_date = _ts(nullable=True)
    content_type = Column(String, nullable=False, default="blog")  # blog | documentation | research
    content_hash = Column(String, nullable=False)
    created_at = _ts(nullable=False, default=_now)
    updated_at = _ts(nullable=False, default=_now, onupdate=_now)

    source = relationship("Source", back_populates="documents")
    chunks = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")

    __table_args__ = (Index("ix_documents_source_id", "source_id"),)


class Chunk(Base):
    """A heading-scoped slice of a document, or a machine-written diagram description."""

    __tablename__ = "chunks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    chunk_index = Column(Integer, nullable=False, default=0)
    heading = Column(Text, nullable=True)
    chunk_text = Column(Text, nullable=False)
    embedding = Column(Vector(EMBEDDING_DIM), nullable=True)
    # Keyword search: ParadeDB BM25 index over heading + chunk_text, created in the
    # migration (SQLAlchemy cannot express `USING paradedb` with tokenizer casts).
    # Diagram chunks (LlamaParse): description text linked to the article and image
    is_diagram = Column(Boolean, nullable=False, default=False, server_default="false")
    image_url = Column(String, nullable=True)
    machine_generated = Column(Boolean, nullable=False, default=False, server_default="false")
    chunk_metadata = Column(JSON, nullable=True)
    created_at = _ts(nullable=False, default=_now)

    document = relationship("Document", back_populates="chunks")

    __table_args__ = (
        Index("ix_chunks_document_id", "document_id"),
        Index(
            "ix_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class Job(Base):
    """Ingestion work item. Manual and scheduled runs create jobs; a worker runs them."""

    __tablename__ = "jobs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    type = Column(String, nullable=False)  # ingest_source | ingest_url
    status = Column(String, nullable=False, default="queued")  # queued|running|done|failed
    source_id = Column(UUID(as_uuid=True), ForeignKey("sources.id", ondelete="CASCADE"), nullable=True)
    payload = Column(JSON, nullable=True)
    error = Column(Text, nullable=True)
    attempts = Column(Integer, nullable=False, default=0)
    created_at = _ts(nullable=False, default=_now)
    started_at = _ts(nullable=True)
    finished_at = _ts(nullable=True)

    __table_args__ = (
        Index("ix_jobs_status", "status"),
        # at most one active run per source
        Index(
            "uq_jobs_one_active_per_source",
            "source_id",
            unique=True,
            postgresql_where="status IN ('queued', 'running') AND source_id IS NOT NULL",
        ),
    )


class Feedback(Base):
    """A thumbs rating for one answer, linked to its trace for offline review.

    Rows with a low score are the raw material for the evaluation set: the
    question and answer are kept so a failure can be turned into a task later.
    """

    __tablename__ = "feedback"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    trace_id = Column(String, nullable=True)
    score = Column(Float, nullable=False)  # -1..1; thumbs use 0 (down) and 1 (up)
    comment = Column(Text, nullable=True)
    question = Column(Text, nullable=True)
    answer = Column(Text, nullable=True)
    sources = Column(JSON, nullable=True)
    interface = Column(String, nullable=False, default="api")  # api | telegram
    created_at = _ts(nullable=False, default=_now)

    __table_args__ = (
        Index("ix_feedback_created_at", "created_at"),
        Index("ix_feedback_score", "score"),
    )
