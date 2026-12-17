"""Reranker backed by Qwen3-Reranker-4B on Modal.

No local fallback: if Modal fails, `rerank` raises ModalUnavailableError and the
caller returns RRF order marked as degraded (FIXES.md section 6).
"""

import logging
from typing import List, Optional

from src.services.modal_models.client import ModalModelsClient

logger = logging.getLogger(__name__)


class ModalRerankerClient:
    def __init__(
        self,
        models_client: ModalModelsClient,
        model_name: str,
        max_length: Optional[int] = None,
    ):
        self._client = models_client
        self.model_name = model_name
        self._max_length = max_length

    def rerank(self, query: str, documents: List[str]) -> List[float]:
        """Relevance score per document, in input order. Raises on failure."""
        return self._client.rerank(query, documents, max_length=self._max_length)

    def rerank_batch(
        self, queries: List[str], documents: List[List[str]]
    ) -> List[List[float]]:
        """Scores per query-document group in request order. Raises on failure."""
        return self._client.rerank_batch(queries, documents, max_length=self._max_length)
