import logging
from typing import Optional

import redis
from src.config import Settings
from src.services.cache.client import CacheClient
from src.services.cache.query_embeddings import QueryEmbeddingCache

logger = logging.getLogger(__name__)


def make_redis_client(settings: Settings) -> redis.Redis:
    """Create Redis client with connection pooling."""
    redis_settings = settings.redis

    try:
        client = redis.Redis(
            host=redis_settings.host,
            port=redis_settings.port,
            password=redis_settings.password if redis_settings.password else None,
            db=redis_settings.db,
            decode_responses=redis_settings.decode_responses,
            socket_timeout=redis_settings.socket_timeout,
            socket_connect_timeout=redis_settings.socket_connect_timeout,
            retry_on_timeout=True,
            retry_on_error=[redis.ConnectionError, redis.TimeoutError],
        )

        # Test connection
        client.ping()
        logger.info(f"Connected to Redis at {redis_settings.host}:{redis_settings.port}")
        return client

    except redis.ConnectionError as e:
        logger.error(f"Failed to connect to Redis: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error creating Redis client: {e}")
        raise


def make_query_embedding_cache(
    settings: Settings, redis_client: Optional[redis.Redis] = None
) -> Optional[QueryEmbeddingCache]:
    """Optional exact-match query-embedding cache; Redis failure disables it."""
    from src.services.embeddings.sentence_transformers.factory import (
        EMBED_QUERY_PROMPT_VERSION,
    )

    try:
        client = redis_client or make_redis_client(settings)
    except Exception as exc:  # noqa: BLE001 - caching is optional
        logger.warning("Redis unavailable, query embedding cache disabled: %s", exc)
        return None
    return QueryEmbeddingCache(
        client,
        model_name=settings.embeddings.model_name,
        prompt_version=EMBED_QUERY_PROMPT_VERSION,
        ttl_hours=settings.redis.ttl_hours,
    )


def make_cache_client(settings: Settings, version_provider=None) -> CacheClient:
    """Create exact match cache client.

    `version_provider` is the repository's corpus version; cached answers are
    invalidated when it changes.
    """
    try:
        redis_client = make_redis_client(settings)
        cache_client = CacheClient(redis_client, settings.redis, version_provider=version_provider)
        logger.info("Exact match cache client created successfully")
        return cache_client
    except Exception as e:
        logger.error(f"Failed to create cache client: {e}")
        raise
