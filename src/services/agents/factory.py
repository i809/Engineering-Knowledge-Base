from typing import Optional

from src.services.langfuse.client import LangfuseTracer
from src.services.nvidia_nim.client import NVIDIANIMClient
from src.services.search.service import SearchService

from .agentic_rag import AgenticRAGService
from .config import GraphConfig


def make_agentic_rag_service(
    search_service: SearchService,
    nvidia_nim_client: NVIDIANIMClient,
    langfuse_tracer: Optional[LangfuseTracer] = None,
    top_k: int = 3,
    model: str = "",
) -> AgenticRAGService:
    """Create an AgenticRAGService with the shared search service.

    :param search_service: Shared hybrid search (same instance as the API uses)
    :param nvidia_nim_client: Client for LLM generation
    :param langfuse_tracer: Optional Langfuse tracer for observability
    :param top_k: Chunks retrieved per sub-question
    :param model: LLM model name; empty means the server's configured model
    :returns: Configured AgenticRAGService instance
    """
    return AgenticRAGService(
        nvidia_nim_client=nvidia_nim_client,
        search_service=search_service,
        langfuse_tracer=langfuse_tracer,
        graph_config=GraphConfig(top_k=top_k, model=model),
    )
