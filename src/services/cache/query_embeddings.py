"""Exact-match Redis cache for query embeddings.

A query vector depends only on the embedding model, the query prompt and the
query text, not on the stored corpus. Caching it avoids paying Modal again for
repeated sub-questions, MCP calls and agent retries.

Failures are never stored: the caller only reaches ``set`` after a successful
embedding call. Redis errors become a cache miss so search keeps working.
"""

import hashlib
import json
import logging
from datetime import timedelta
from typing import List, Optional

import redis
from src.observability.metrics import CACHE_REQUESTS_TOTAL

logger = logging.getLogger(__name__)


class QueryEmbeddingCache:
    def __init__(
        self,
        redis_client: redis.Redis,
        model_name: str,
        prompt_version: str,
        ttl_hours: int,
    ):
        self._redis = redis_client
        self._model_name = model_name
        self._prompt_version = prompt_version
        self._ttl = timedelta(hours=ttl_hours)

    def _key(self, query: str) -> str:
        data = json.dumps(
            {
                "query": query,
                "model": self._model_name,
                "prompt_version": self._prompt_version,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(data.encode()).hexdigest()[:32]
        return f"query_embedding:{digest}"

    def get(self, query: str) -> Optional[List[float]]:
        """Return the cached vector, or None on a miss or any Redis/JSON error."""
        try:
            raw = self._redis.get(self._key(query))
            if not raw:
                CACHE_REQUESTS_TOTAL.labels(
                    cache="query_embedding", result="miss"
                ).inc()
                return None
            value = json.loads(raw)
            if not isinstance(value, list):
                logger.warning("Ignoring malformed query embedding cache entry")
                CACHE_REQUESTS_TOTAL.labels(
                    cache="query_embedding", result="error"
                ).inc()
                return None
            CACHE_REQUESTS_TOTAL.labels(
                cache="query_embedding", result="hit"
            ).inc()
            return [float(item) for item in value]
        except Exception as exc:  # noqa: BLE001 - the cache is optional
            logger.warning("Query embedding cache read failed: %s", exc)
            CACHE_REQUESTS_TOTAL.labels(cache="query_embedding", result="error").inc()
            return None

    def set(self, query: str, vector: List[float]) -> bool:
        """Store a successful vector; a Redis error is logged and ignored."""
        try:
            self._redis.set(self._key(query), json.dumps(vector), ex=self._ttl)
            return True
        except Exception as exc:  # noqa: BLE001 - the cache is optional
            logger.warning("Query embedding cache write failed: %s", exc)
            return False
