"""API test fixtures: real routers, fake services via FastAPI dependency overrides.

The app lifespan is not run, so nothing connects to Postgres, Modal, NVIDIA NIM or Redis.
"""

from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from src import dependencies as deps
from src.config import Settings
from src.main import app
from src.services.langfuse.client import LangfuseTracer
from src.services.nvidia_nim.client import LLMResult
from src.services.search.service import SearchResult


def hit(url="https://cerebras.ai/blog/a", domain="cerebras.ai", text="Wafer-scale memory cut latency."):
    return {
        "id": "c1",
        "chunk_text": text,
        "title": "Scaling inference",
        "source_domain": domain,
        "content_url": url,
        "content_type": "blog",
        "rrf_score": 0.03,
        "rerank_score": 0.9,
    }


@pytest.fixture
def search_service():
    service = MagicMock()
    service.search.return_value = SearchResult(hits=[hit()], degraded=False, confidence="ok")
    return service


@pytest.fixture
def nim_client():
    nim = MagicMock()
    nim.generate = AsyncMock(return_value="Use wafer-scale memory. [1]")
    nim.generate_with_usage = AsyncMock(
        return_value=LLMResult(text="Use wafer-scale memory. [1]", model="test-model")
    )
    nim.health_check = AsyncMock(return_value=True)

    async def _stream(prompt, system_prompt=None, **_):
        for piece in ("Use ", "wafer-scale ", "memory."):
            yield piece

    nim.generate_stream = _stream
    return nim


@pytest.fixture
async def client(search_service, nim_client):
    database = MagicMock()

    @contextmanager
    def _session():
        yield MagicMock()

    database.get_session = _session

    settings = Settings()
    app.dependency_overrides.update(
        {
            deps.get_search_service: lambda: search_service,
            deps.get_nvidia_nim_client: lambda: nim_client,
            deps.get_langfuse_tracer: lambda: LangfuseTracer(settings),
            deps.get_cache_client: lambda: None,
            deps.get_database: lambda: database,
            deps.get_knowledge_repo: lambda: MagicMock(),
        }
    )
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            yield c
    finally:
        app.dependency_overrides.clear()
