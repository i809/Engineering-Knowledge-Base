from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from .models import GradingResult, GuardrailScoring, SourceItem


class AgentState(TypedDict):
    """State of the agentic RAG workflow.

    :cvar messages: Conversation messages; ``add_messages`` appends instead of replacing.
    :cvar original_query: The user's question, before any splitting or rewriting.
    :cvar sub_questions: Questions searched in the current round (at most 4).
    :cvar weak_questions: Sub-questions with no or low-confidence results, retried once.
    :cvar retrieval_attempts: Search rounds performed.
    :cvar guardrail_result: Scope check score and reason.
    :cvar routing_decision: Next node chosen by grading ("generate_answer" | "rewrite_query").
    :cvar retrieved: Every unique hit retrieved so far, carried through for the answer.
    :cvar relevant_hits: Hits that passed grading (the answer's context).
    :cvar relevant_sources: Cited sources taken from stored document URLs.
    :cvar grading_results: One grading result per retrieved chunk.
    :cvar rewritten_query: Last rewritten query (for the response and debugging).
    :cvar answer_generation_failed: True when the LLM failed and only sources were returned.
    :cvar search_degraded: True when a search round fell back to BM25/degraded results.
    :cvar budget_exhausted: True when the request deadline ended further model work.
    :cvar metadata: Runtime metadata for tracing.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    original_query: Optional[str]
    sub_questions: List[str]
    weak_questions: List[str]
    retrieval_attempts: int
    guardrail_result: Optional[GuardrailScoring]
    routing_decision: Optional[str]
    retrieved: List[Dict[str, Any]]
    relevant_hits: List[Dict[str, Any]]
    relevant_sources: List[SourceItem]
    grading_results: List[GradingResult]
    rewritten_query: Optional[str]
    answer_generation_failed: bool
    search_degraded: bool
    budget_exhausted: bool
    metadata: Dict[str, Any]
