from typing import Any, Dict

from pydantic import BaseModel, Field
from src.config import Settings, get_settings


class GraphConfig(BaseModel):
    """Configuration for one AgenticRAGService.

    :param max_retrieval_attempts: Search rounds per request (initial + one retry)
    :param guardrail_threshold: Minimum scope score (0-100) to continue
    :param model: LLM model name; empty means the server's configured NVIDIA NIM model
    :param temperature: Temperature for answer generation
    :param top_k: Chunks retrieved per sub-question
    :param max_sub_questions: Cap on sub-questions after splitting
    :param rerank_threshold: Minimum rerank score for a chunk to count as relevant
    :param metadata: Additional runtime metadata for tracking and analytics
    :param settings: Application settings instance for environment and service config
    """

    max_retrieval_attempts: int = 2
    guardrail_threshold: int = 60
    model: str = ""
    temperature: float = 0.0
    top_k: int = 3
    max_sub_questions: int = 4
    rerank_threshold: float = Field(default_factory=lambda: get_settings().reranker.low_confidence_threshold)
    metadata: Dict[str, Any] = {}
    settings: Settings = Field(default_factory=get_settings)
