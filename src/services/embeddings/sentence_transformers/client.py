import logging
from typing import List, Optional

import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class SentenceTransformersEmbeddingsClient:
    """Local embeddings client using SentenceTransformers (CPU-optimized)."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        cache_folder: str = "./models/sentence-transformers",
    ):
        """
        Initialize the embeddings client.

        Args:
            model_name: Name of the SentenceTransformer model to use
            device: Device to run on ('cpu', 'cuda', 'mps') - forced to 'cpu' per requirements
            cache_folder: Directory to cache the model
        """
        self.model_name = model_name
        self.device = device
        self.cache_folder = cache_folder

        # Force CPU if requested - user specified CPU only
        if device == "cpu" or not torch.cuda.is_available():
            actual_device = "cpu"
        else:
            actual_device = device

        logger.info(
            f"Loading SentenceTransformer model: {model_name} on {actual_device} (cache: {cache_folder})"
        )

        self.model = SentenceTransformer(
            model_name,
            cache_folder=cache_folder,
            device=actual_device,
        )

        self.dimension = self.model.get_sentence_embedding_dimension()
        logger.info(f"Model loaded: {model_name} (dim={self.dimension}) on {actual_device}")

    def embed_passages(
        self, texts: List[str], batch_size: int = 32, normalize: bool = True
    ) -> List[List[float]]:
        """
        Embed a list of passages (documents).

        Args:
            texts: List of text passages to embed
            batch_size: Batch size for encoding
            normalize: Whether to L2-normalize embeddings (required for cosine similarity)

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        logger.debug(f"Embedding {len(texts)} passages with batch_size={batch_size}")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
            device=self.device,
        )

        return embeddings.tolist()

    def embed_query(self, query: str, normalize: bool = True) -> List[float]:
        """
        Embed a single query.

        Args:
            query: Query text to embed
            normalize: Whether to L2-normalize the embedding

        Returns:
            Embedding vector for the query
        """
        embedding = self.model.encode(
            [query],
            normalize_embeddings=normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
            device=self.device,
        )

        return embedding[0].tolist()

    def get_dimension(self) -> int:
        """Get the embedding dimension."""
        return self.dimension

    def get_model_name(self) -> str:
        """Get the model name."""
        return self.model_name