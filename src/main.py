"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from src.config import get_settings
from src.db.factory import make_database
from src.middlewares import RateLimitMiddleware, RequestContextMiddleware
from src.observability.logging import configure_logging
from src.repositories.knowledge import KnowledgeRepository
from src.routers.agentic_ask import router as agentic_ask_router
from src.routers.ask import ask_router, stream_router
from src.routers.knowledge import router as knowledge_router
from src.routers.metrics import router as metrics_router
from src.routers.ping import router as ping_router
from src.services.agents.factory import make_agentic_rag_service
from src.services.embeddings.sentence_transformers.factory import make_models_client
from src.services.langfuse.client import LangfuseTracer
from src.services.nvidia_nim.factory import make_nvidia_nim_client
from src.services.search.factory import make_search_service

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info("Starting application...")

    database = make_database()
    app.state.database = database
    app.state.knowledge_repo = KnowledgeRepository(database.get_session)

    models_client = make_models_client(settings)
    app.state.models_client = models_client

    # Optional services: the API keeps working without them
    app.state.cache_client = None
    try:
        from src.services.cache.factory import make_cache_client

        app.state.cache_client = make_cache_client(
            settings, version_provider=app.state.knowledge_repo.corpus_version
        )
    except Exception as exc:
        logger.warning("Redis unavailable, caching disabled: %s", exc)

    app.state.search_service = make_search_service(
        settings,
        app.state.knowledge_repo,
        models_client,
        query_cache_redis=(
            app.state.cache_client.redis if app.state.cache_client is not None else None
        ),
    )

    app.state.nvidia_nim_client = make_nvidia_nim_client(settings.nvidia_nim)
    app.state.langfuse_tracer = LangfuseTracer(settings)

    app.state.rate_limiter = None
    if app.state.cache_client and settings.rate_limit.enabled:
        from src.services.cache.rate_limit import RedisRateLimiter

        app.state.rate_limiter = RedisRateLimiter(
            app.state.cache_client.redis, settings.rate_limit.requests_per_minute
        )

    app.state.agentic_rag_service = make_agentic_rag_service(
        search_service=app.state.search_service,
        nvidia_nim_client=app.state.nvidia_nim_client,
        langfuse_tracer=app.state.langfuse_tracer,
        top_k=settings.vector_search.top_k_default,
        model=settings.nvidia_nim.model,
    )

    logger.info("Application started")
    yield

    logger.info("Shutting down application...")
    models_client.close()
    database.teardown()
    logger.info("Application shutdown complete")


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging()
    app = FastAPI(
        title=settings.service_name,
        description="Engineering knowledge base: hybrid search and agentic RAG",
        version=settings.app_version,
        lifespan=lifespan,
    )
    app.add_middleware(
        RateLimitMiddleware,
        enabled=settings.rate_limit.enabled,
        api_keys=(settings.auth.reader_key, settings.auth.admin_key),
    )
    app.add_middleware(RequestContextMiddleware)
    app.include_router(ping_router, prefix="/api/v1")
    app.include_router(knowledge_router, prefix="/api/v1")
    app.include_router(ask_router, prefix="/api/v1")
    app.include_router(stream_router, prefix="/api/v1")
    app.include_router(agentic_ask_router)
    app.include_router(metrics_router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.main:app", host="0.0.0.0", port=8000, reload=True)
