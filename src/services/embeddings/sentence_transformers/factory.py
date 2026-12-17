"""Embeddings service: Qwen3-Embedding-4B (1024-dim) on Modal only.

Vectors from different models are never mixed, so there is no local fallback.
On Modal failure the methods raise ModalUnavailableError: search then falls back
to BM25 only, and ingestion waits and retries.

(Module path kept so existing imports of EmbeddingsClientWrapper keep working.)
"""

import logging
from typing import List, Optional

from src.config import Settings
from src.services.cache.query_embeddings import QueryEmbeddingCache
from src.services.modal_models.client import ModalModelsClient

logger = logging.getLogger(__name__)

# Bump when the query instruction on the Modal service changes.
EMBED_QUERY_PROMPT_VERSION = "embed-query-v1"


class EmbeddingsClientWrapper:
    def __init__(
        self,
        models_client: ModalModelsClient,
        model_name: str,
        dimension: int,
        query_cache: Optional[QueryEmbeddingCache] = None,
    ):
        self._client = models_client
        self._model_name = model_name
        self._dimension = dimension
        self._query_cache = query_cache

    def embed_passages(self, texts: List[str], batch_size: int = 64) -> List[List[float]]:
        vectors = self._client.embed(texts, is_query=False)
        self._check(vectors)
        return vectors

    def embed_query(self, query: str) -> List[float]:
        cached = self._cached_query(query)
        if cached is not None:
            return cached
        vectors = self._client.embed([query], is_query=True)
        self._check(vectors)
        self._store_query(query, vectors[0])
        return vectors[0]

    def embed_queries(self, queries: List[str]) -> List[List[float]]:
        """Embed all query texts with one model call, reusing exact cache hits."""
        if not queries:
            return []
        cached: List[Optional[List[float]]] = [self._cached_query(query) for query in queries]
        missing = [i for i, vector in enumerate(cached) if vector is None]
        if missing:
            vectors = self._client.embed([queries[i] for i in missing], is_query=True)
            self._check(vectors)
            for i, vector in zip(missing, vectors):
                cached[i] = vector
                self._store_query(queries[i], vector)
        out: List[List[float]] = []
        for query, vector in zip(queries, cached):
            if vector is None:
                raise RuntimeError(f"no embedding returned for query: {query[:80]!r}")
            out.append(vector)
        return out

    def _cached_query(self, query: str) -> Optional[List[float]]:
        if self._query_cache is None:
            return None
        vector = self._query_cache.get(query)
        if vector is None:
            return None
        if len(vector) != self._dimension:
            logger.warning("Ignoring cached query embedding with the wrong dimension")
            return None
        return vector

    def _store_query(self, query: str, vector: List[float]) -> None:
        if self._query_cache is not None:
            self._query_cache.set(query, vector)

    def _check(self, vectors: List[List[float]]) -> None:
        for v in vectors:
            if len(v) != self._dimension:
                raise ValueError(
                    f"Embedding dimension {len(v)} != expected {self._dimension}"
                )

    def get_dimension(self) -> int:
        return self._dimension

    def get_model_name(self) -> str:
        return self._model_name

    def close(self) -> None:
        self._client.close()


def make_models_client(settings: Settings) -> ModalModelsClient:
    m = settings.modal
    return ModalModelsClient(
        base_url=m.base_url,
        api_key=m.api_key,
        timeout_seconds=m.timeout_seconds,
        embed_batch_size=m.embed_batch_size,
        max_concurrent_requests=m.max_concurrent_requests,
        queue_timeout_seconds=m.queue_timeout_seconds,
    )


def make_embeddings_service(
    settings: Settings,
    models_client: ModalModelsClient,
    query_cache: Optional[QueryEmbeddingCache] = None,
) -> EmbeddingsClientWrapper:
    e = settings.embeddings
    return EmbeddingsClientWrapper(
        models_client, e.model_name, e.embedding_dimension, query_cache=query_cache
    )
