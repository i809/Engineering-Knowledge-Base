from typing import Optional

from src.config import Settings, get_settings
from src.repositories.knowledge import KnowledgeRepository
from src.services.embeddings.sentence_transformers.factory import make_embeddings_service

from .hybrid_indexer import HybridIndexingService
from .text_chunker import TextChunker


def make_hybrid_indexing_service(
    knowledge_repo: KnowledgeRepository,
    settings: Optional[Settings] = None,
) -> HybridIndexingService:
    """Factory function to create hybrid indexing service.

    Creates a new service instance each time.

    :param knowledge_repo: Knowledge repository for pgvector/tsvector indexing
    :param settings: Optional settings instance
    :returns: HybridIndexingService instance
    """
    if settings is None:
        settings = get_settings()

    # Create dependencies using configuration
    chunker = TextChunker(
        chunk_size=settings.chunking.chunk_size,
        overlap_size=settings.chunking.overlap_size,
        min_chunk_size=settings.chunking.min_chunk_size,
    )
    embeddings_client = make_embeddings_service(settings)

    # Create indexing service
    return HybridIndexingService(
        chunker=chunker,
        embeddings_client=embeddings_client,
        knowledge_repo=knowledge_repo,
    )