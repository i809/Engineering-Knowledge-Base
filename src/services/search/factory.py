"""Build the shared search service from settings.

The API and the MCP server each own a process, so each builds its own service
around the same repository, embedding client and reranker.
"""

from src.config import Settings
from src.services.search.service import SearchService


def make_search_service(
    settings: Settings,
    repo,
    models_client,
    embeddings=None,
    query_cache_redis=None,
) -> SearchService:
    from src.services.cache.factory import make_query_embedding_cache
    from src.services.embeddings.sentence_transformers.factory import make_embeddings_service
    from src.services.reranker.factory import make_reranker_client

    if embeddings is None:
        embeddings = make_embeddings_service(
            settings,
            models_client,
            query_cache=make_query_embedding_cache(settings, query_cache_redis),
        )

    return SearchService(
        repo=repo,
        embeddings=embeddings,
        reranker=make_reranker_client(settings, models_client),
        cooldown_seconds=settings.modal.cooldown_seconds,
        low_confidence_threshold=settings.reranker.low_confidence_threshold,
        rrf_candidates=settings.vector_search.rrf_candidates,
        max_per_company=settings.vector_search.balance_max_per_company,
        min_per_question=settings.vector_search.balance_min_per_question,
        max_total=settings.vector_search.balance_max_total,
        modal_cost_per_second=settings.modal.cost_per_second,
    )
