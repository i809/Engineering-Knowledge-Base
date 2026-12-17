import hashlib
import json
import logging
from datetime import timedelta
from typing import Callable, Optional

import redis
from src.config import RedisSettings
from src.observability.metrics import CACHE_REQUESTS_TOTAL
from src.schemas.api.ask import AskRequest, AskResponse

logger = logging.getLogger(__name__)


class CacheClient:
    """Redis-based exact match cache for RAG queries.

    `version_provider` returns a token that changes whenever sources or documents
    change (the repository derives it from the corpus). Without it, an answer
    cached before a source was added or removed would outlive the change.
    """

    def __init__(
        self,
        redis_client: redis.Redis,
        settings: RedisSettings,
        version_provider: Optional[Callable[[], str]] = None,
    ):
        self.redis = redis_client
        self.settings = settings
        self.ttl = timedelta(hours=settings.ttl_hours)
        self._version_provider = version_provider

    def _generate_cache_key(self, request: AskRequest) -> str:
        """Generate exact cache key based on request parameters and corpus version."""
        key_data = {
            "query": request.query,
            "model": request.model,
            "top_k": request.top_k,
            "use_hybrid": request.use_hybrid,
            "categories": sorted(request.categories) if request.categories else [],
        }
        key_string = json.dumps(key_data, sort_keys=True)
        key_hash = hashlib.sha256(key_string.encode()).hexdigest()[:16]
        version = self._version_provider() if self._version_provider else ""
        return f"exact_cache:{key_hash}:{version}"

    async def find_cached_response(self, request: AskRequest) -> Optional[AskResponse]:
        """Find cached response for exact query match."""
        try:
            cache_key = self._generate_cache_key(request)

            # Simple Redis GET operation - O(1)
            cached_response = self.redis.get(cache_key)

            if cached_response:
                try:
                    response_data = json.loads(cached_response)
                    logger.info(f"Cache hit for exact query match")
                    CACHE_REQUESTS_TOTAL.labels(cache="response", result="hit").inc()
                    return AskResponse(**response_data)
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to deserialize cached response: {e}")
                    CACHE_REQUESTS_TOTAL.labels(cache="response", result="error").inc()
                    return None

            CACHE_REQUESTS_TOTAL.labels(cache="response", result="miss").inc()
            return None

        except Exception as e:
            logger.error(f"Error checking cache: {e}")
            CACHE_REQUESTS_TOTAL.labels(cache="response", result="error").inc()
            return None

    async def store_response(self, request: AskRequest, response: AskResponse) -> bool:
        """Store response for exact query matching."""
        try:
            cache_key = self._generate_cache_key(request)

            # Simple Redis SET operation with TTL
            success = self.redis.set(cache_key, response.model_dump_json(), ex=self.ttl)

            if success:
                logger.info(f"Stored response in exact cache with key {cache_key[:16]}...")
                return True
            else:
                logger.warning(f"Failed to store response in cache")
                return False

        except Exception as e:
            logger.error(f"Error storing in cache: {e}")
            return False
