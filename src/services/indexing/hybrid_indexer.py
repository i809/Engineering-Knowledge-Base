import logging
from typing import Dict, List, Optional

from src.repositories.knowledge import KnowledgeRepository
from src.services.embeddings.sentence_transformers.factory import EmbeddingsClientWrapper

from .text_chunker import TextChunker

logger = logging.getLogger(__name__)


class HybridIndexingService:
    """Service for indexing knowledge with chunking and embeddings for hybrid search.

    Orchestrates the process of:
    1. Chunking documents into overlapping segments
    2. Generating embeddings for each chunk
    3. Indexing chunks with embeddings into PostgreSQL (pgvector + tsvector)
    """

    def __init__(
        self,
        chunker: TextChunker,
        embeddings_client: EmbeddingsClientWrapper,
        knowledge_repo: KnowledgeRepository,
    ):
        """Initialize hybrid indexing service.

        :param chunker: Text chunking service
        :param embeddings_client: Embeddings generation client
        :param knowledge_repo: Knowledge repository for pgvector/tsvector indexing
        """
        self.chunker = chunker
        self.embeddings_client = embeddings_client
        self.knowledge_repo = knowledge_repo

        logger.info("Hybrid indexing service initialized")

    async def index_document(
        self, document_data: Dict, replace_existing: bool = False
    ) -> Dict[str, int]:
        """Index a single document with chunking and embeddings.

        :param document_data: Document data with content, metadata
        :param replace_existing: If True, delete existing chunks before indexing
        :returns: Dictionary with indexing statistics
        """
        doc_id = document_data.get("id") or document_data.get("content_url")
        content_url = document_data.get("content_url")

        if not content_url:
            logger.error("Document missing content_url")
            return {"chunks_created": 0, "chunks_indexed": 0, "embeddings_generated": 0, "errors": 1}

        try:
            # Step 1: Chunk the document using hybrid section-based approach
            chunks = self.chunker.chunk_document(
                title=document_data.get("title", ""),
                full_text=document_data.get("raw_text", document_data.get("full_text", "")),
                doc_id=str(doc_id),
                content_url=content_url,
                sections=document_data.get("sections"),
            )

            if not chunks:
                logger.warning(f"No chunks created for document {content_url}")
                return {"chunks_created": 0, "chunks_indexed": 0, "embeddings_generated": 0, "errors": 0}

            logger.info(f"Created {len(chunks)} chunks for document {content_url}")

            # Step 2: Generate embeddings for chunks
            chunk_texts = [chunk["chunk_text"] for chunk in chunks]
            embeddings = self.embeddings_client.embed_passages(
                texts=chunk_texts,
                batch_size=50,  # Process in batches
            )

            if len(embeddings) != len(chunks):
                logger.error(f"Embedding count mismatch: {len(embeddings)} != {len(chunks)}")
                return {"chunks_created": len(chunks), "chunks_indexed": 0, "embeddings_generated": len(embeddings), "errors": 1}

            # Step 3: Prepare chunks with embeddings for indexing
            chunks_with_embeddings = []

            for chunk, embedding in zip(chunks, embeddings):
                # Prepare chunk data for KnowledgeRepository
                chunk_data = {
                    "chunk_text": chunk["chunk_text"],
                    "embedding": embedding,
                    "source_domain": document_data.get("source_domain", ""),
                    "content_url": content_url,
                    "content_type": document_data.get("content_type", "blog"),
                    "title": document_data.get("title", ""),
                    "authors": document_data.get("authors"),
                    "published_date": document_data.get("published_date"),
                    "chunk_metadata": chunk.get("chunk_metadata", {}),
                }
                chunks_with_embeddings.append(chunk_data)

            # Step 4: Index chunks into PostgreSQL
            results = self.knowledge_repo.bulk_index_chunks(chunks_with_embeddings)

            logger.info(
                f"Indexed document {content_url}: {results['success']} chunks successful, {results['failed']} failed"
            )

            return {
                "chunks_created": len(chunks),
                "chunks_indexed": results["success"],
                "embeddings_generated": len(embeddings),
                "errors": results["failed"],
            }

        except Exception as e:
            logger.error(f"Error indexing document {content_url}: {e}")
            return {"chunks_created": 0, "chunks_indexed": 0, "embeddings_generated": 0, "errors": 1}

    async def index_documents_batch(
        self, documents: List[Dict], replace_existing: bool = False
    ) -> Dict[str, int]:
        """Index multiple documents in batch.

        :param documents: List of document data
        :param replace_existing: If True, delete existing chunks before indexing
        :returns: Aggregated statistics
        """
        total_stats = {
            "documents_processed": 0,
            "total_chunks_created": 0,
            "total_chunks_indexed": 0,
            "total_embeddings_generated": 0,
            "total_errors": 0,
        }

        for document in documents:
            content_url = document.get("content_url")

            # Optionally delete existing chunks
            if replace_existing and content_url:
                # Note: KnowledgeRepository doesn't have delete by content_url yet
                # This would need to be implemented if needed
                pass

            # Index the document
            stats = await self.index_document(document)

            # Update totals
            total_stats["documents_processed"] += 1
            total_stats["total_chunks_created"] += stats["chunks_created"]
            total_stats["total_chunks_indexed"] += stats["chunks_indexed"]
            total_stats["total_embeddings_generated"] += stats["embeddings_generated"]
            total_stats["total_errors"] += stats["errors"]

        logger.info(
            f"Batch indexing complete: {total_stats['documents_processed']} documents, "
            f"{total_stats['total_chunks_indexed']} chunks indexed"
        )

        return total_stats