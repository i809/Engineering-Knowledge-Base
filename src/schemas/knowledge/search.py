from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class SearchHit(BaseModel):
    """A single search result hit."""

    model_config = ConfigDict(extra="allow")

    id: str
    chunk_text: str
    source_domain: str
    content_url: str
    content_type: str
    title: str
    authors: Optional[List[str]] = None
    published_date: Optional[datetime] = None
    chunk_metadata: Optional[Dict[str, Any]] = None

    # Scores from different search methods
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None


class SearchRequest(BaseModel):
    """Request schema for hybrid search."""

    model_config = ConfigDict(extra="allow")

    query: str = Field(..., min_length=1, description="Search query text")
    query_embedding: Optional[List[float]] = Field(
        None, description="Pre-computed query embedding (optional)"
    )
    top_k: int = Field(10, ge=1, le=100, description="Number of results to return")
    source_domain: Optional[str] = Field(
        None, description="Filter by source domain (e.g., cerebras.ai)"
    )
    content_type: Optional[str] = Field(
        None, description="Filter by content type (blog, documentation, technical_post)"
    )
    use_rrf: bool = Field(True, description="Use RRF fusion (default: true)")


class SearchResponse(BaseModel):
    """Response schema for hybrid search."""

    model_config = ConfigDict(extra="allow")

    query: str
    hits: List[SearchHit]
    total_hits: int
    search_time_ms: float
    used_rrf: bool
    degraded: bool = False  # True when Modal was cold/down (BM25-only or no rerank)
    confidence: str = "unknown"  # ok | low | unknown


class SourceInfo(BaseModel):
    """Information about a knowledge source."""

    model_config = ConfigDict(extra="allow")

    source_domain: str
    content_type: str
    chunk_count: int
    latest_date: Optional[str] = None


class SourcesResponse(BaseModel):
    """Response for listing all sources."""

    model_config = ConfigDict(extra="allow")

    sources: List[SourceInfo]
    total_sources: int