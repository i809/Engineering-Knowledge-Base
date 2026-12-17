"""Prometheus scrape endpoint."""

from fastapi import APIRouter
from fastapi.responses import Response
from src.observability.metrics import CONTENT_TYPE_LATEST, render_metrics

router = APIRouter()


@router.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(content=render_metrics(), media_type=CONTENT_TYPE_LATEST)
