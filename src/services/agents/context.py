import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from src.services.nvidia_nim.client import NVIDIANIMClient
from src.services.search.service import SearchService

if TYPE_CHECKING:
    from langfuse._client.span import LangfuseSpan
    from src.services.langfuse.client import LangfuseTracer


@dataclass
class Context:
    """Runtime context for agent dependencies.

    :param search_service: Shared hybrid search (the same service every interface uses)
    :param nvidia_nim_client: Client for LLM generation (OpenAI-compatible endpoint)
    :param langfuse_tracer: Optional tracer for observability
    :param trace: Current Langfuse span (if tracing is enabled)
    :param langfuse_enabled: Whether Langfuse tracing is enabled
    :param model_name: Model to use for LLM calls
    :param temperature: Temperature for answer generation
    :param top_k: Chunks retrieved per sub-question
    :param max_retrieval_attempts: Search rounds per request
    :param guardrail_threshold: Minimum scope score (0-100)
    :param max_sub_questions: Cap on sub-questions after splitting
    :param rerank_threshold: Minimum rerank score for a chunk to count as relevant
    :param deadline: Monotonic timestamp when the request budget expires; None = unbounded
    """

    search_service: SearchService
    nvidia_nim_client: NVIDIANIMClient
    langfuse_tracer: Optional["LangfuseTracer"] = None
    trace: Optional["LangfuseSpan"] = None
    langfuse_enabled: bool = False
    model_name: str = ""
    temperature: float = 0.0
    top_k: int = 3
    max_retrieval_attempts: int = 2
    guardrail_threshold: int = 60
    max_sub_questions: int = 4
    rerank_threshold: float = 0.3
    deadline: Optional[float] = None

    def remaining_seconds(self) -> Optional[float]:
        """Seconds left in the request budget, or None when no deadline is set."""
        if self.deadline is None:
            return None
        return self.deadline - time.monotonic()

    def budget_expired(self) -> bool:
        """True when the request deadline has passed."""
        remaining = self.remaining_seconds()
        return remaining is not None and remaining <= 0
