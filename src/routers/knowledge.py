"""Knowledge base router for hybrid search and source management."""

import time
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from src.auth import require_reader
from src.dependencies import KnowledgeRepoDep, SearchServiceDep
from src.schemas.knowledge.search import SearchHit, SearchRequest, SearchResponse, SourceInfo, SourcesResponse

router = APIRouter(prefix="/knowledge", tags=["knowledge"], dependencies=[Depends(require_reader)])


@router.post("/hybrid-search", response_model=SearchResponse)
def hybrid_search(request: SearchRequest, search_service: SearchServiceDep):
    """Hybrid search (BM25 + vector, RRF, rerank) across all enabled sources.

    While the Modal models are cold or down, results are BM25-only (or RRF order
    without reranking) and `degraded` is true.
    """
    start_time = time.time()
    result = search_service.search(
        [request.query],
        top_k=request.top_k,
        source_domain=request.source_domain,
    )

    hits = [
        SearchHit(
            id=str(r["id"]),
            chunk_text=r["chunk_text"],
            title=r["title"],
            source_domain=r["source_domain"],
            content_url=r["content_url"],
            content_type=r["content_type"],
            authors=r.get("authors", []),
            published_date=r.get("published_date"),
            chunk_metadata=r.get("chunk_metadata"),
            bm25_score=r.get("bm25_score", 0.0),
            vector_score=r.get("vector_score", 0.0),
            rrf_score=r.get("rrf_score", r.get("score", 0.0)),
            rerank_score=r.get("rerank_score"),
        )
        for r in result.hits
    ]
    return SearchResponse(
        query=request.query,
        hits=hits,
        total_hits=len(hits),
        search_time_ms=(time.time() - start_time) * 1000,
        used_rrf=not result.degraded,
        degraded=result.degraded,
        confidence=result.confidence,
    )


@router.get("/sources", response_model=SourcesResponse)
def list_sources(
    knowledge_repo: KnowledgeRepoDep,
):
    """
    List all available knowledge sources.

    Returns a summary of all source domains in the knowledge base,
    including content types and chunk counts.
    """
    sources = knowledge_repo.get_all_sources()

    source_infos = []
    for s in sources:
        source_infos.append(SourceInfo(
            source_domain=s["source_domain"],
            content_type=s["content_type"],
            chunk_count=s["chunk_count"],
            latest_date=s.get("latest_date"),
        ))

    return SourcesResponse(
        sources=source_infos,
        total_sources=len(source_infos),
    )


@router.get("/sources/{source_domain}", response_model=SourcesResponse)
def get_source(source_domain: str, knowledge_repo: KnowledgeRepoDep):
    """Summary of one enabled source domain."""
    rows = [r for r in knowledge_repo.get_all_sources() if r["source_domain"] == source_domain]
    if not rows:
        raise HTTPException(status_code=404, detail=f"Unknown or disabled source: {source_domain}")
    infos = [SourceInfo(**r) for r in rows]
    return SourcesResponse(sources=infos, total_sources=len(infos))
