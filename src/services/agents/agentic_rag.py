import logging
import time
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from src.observability.metrics import (
    AGENTIC_DEADLINE_EXCEEDED_TOTAL,
    AGENTIC_NODE_DURATION_SECONDS,
    AGENTIC_REQUEST_DURATION_SECONDS,
)
from src.services.langfuse.client import LangfuseTracer
from src.services.nvidia_nim.client import NVIDIANIMClient
from src.services.search.service import SearchService

from .config import GraphConfig
from .context import Context
from .nodes import (
    ainvoke_generate_answer_step,
    ainvoke_grade_documents_step,
    ainvoke_guardrail_step,
    ainvoke_out_of_scope_step,
    ainvoke_rewrite_query_step,
    ainvoke_search_step,
    ainvoke_split_questions_step,
    continue_after_guardrail,
)
from .state import AgentState

logger = logging.getLogger(__name__)


def _timed_node(name: str, step):
    """Observe one graph node's duration under its bounded node-name label."""
    async def node(state, runtime):
        started = time.perf_counter()
        try:
            return await step(state, runtime)
        finally:
            AGENTIC_NODE_DURATION_SECONDS.labels(node=name).observe(
                max(0.0, time.perf_counter() - started)
            )

    return node


class AgenticRAGService:
    """Agentic RAG over the shared SearchService.

    Flow: scope check -> split (at most 4) -> search -> grade by rerank score
    -> retry weak sub-questions once -> answer with citations. Every retrieval
    goes through the same SearchService the API and Telegram bot use.
    """

    def __init__(
        self,
        nvidia_nim_client: NVIDIANIMClient,
        search_service: SearchService,
        langfuse_tracer: Optional[LangfuseTracer] = None,
        graph_config: Optional[GraphConfig] = None,
    ):
        """Initialize the agentic RAG service.

        :param nvidia_nim_client: Client for LLM generation
        :param search_service: Shared hybrid search service
        :param langfuse_tracer: Optional Langfuse tracer
        :param graph_config: Configuration for graph execution
        """
        self.nvidia_nim = nvidia_nim_client
        self.search_service = search_service
        self.langfuse_tracer = langfuse_tracer
        self.graph_config = graph_config or GraphConfig()

        logger.info("Initializing AgenticRAGService with configuration:")
        logger.info("  Model: %s", self.graph_config.model or "(server default)")
        logger.info("  Top-k: %s", self.graph_config.top_k)
        logger.info("  Max retrieval attempts: %s", self.graph_config.max_retrieval_attempts)
        logger.info("  Guardrail threshold: %s", self.graph_config.guardrail_threshold)

        self.graph = self._build_graph()
        logger.info("AgenticRAGService initialized")

    def _build_graph(self):
        """Build and compile the LangGraph workflow."""
        workflow = StateGraph(AgentState, context_schema=Context)

        workflow.add_node("guardrail", _timed_node("guardrail", ainvoke_guardrail_step))
        workflow.add_node(
            "out_of_scope", _timed_node("out_of_scope", ainvoke_out_of_scope_step)
        )
        workflow.add_node(
            "split_questions", _timed_node("split_questions", ainvoke_split_questions_step)
        )
        workflow.add_node("search", _timed_node("search", ainvoke_search_step))
        workflow.add_node(
            "grade_documents",
            _timed_node("grade_documents", ainvoke_grade_documents_step),
        )
        workflow.add_node(
            "rewrite_query", _timed_node("rewrite_query", ainvoke_rewrite_query_step)
        )
        workflow.add_node(
            "generate_answer", _timed_node("generate_answer", ainvoke_generate_answer_step)
        )

        workflow.add_edge(START, "guardrail")
        workflow.add_conditional_edges(
            "guardrail",
            continue_after_guardrail,
            {"continue": "split_questions", "out_of_scope": "out_of_scope"},
        )
        workflow.add_edge("out_of_scope", END)
        workflow.add_edge("split_questions", "search")
        workflow.add_edge("search", "grade_documents")
        workflow.add_conditional_edges(
            "grade_documents",
            lambda state: state.get("routing_decision", "generate_answer"),
            {"generate_answer": "generate_answer", "rewrite_query": "rewrite_query"},
        )
        workflow.add_edge("rewrite_query", "search")
        workflow.add_edge("generate_answer", END)

        compiled = workflow.compile()
        logger.info("Graph compilation successful")
        return compiled

    async def ask(
        self,
        query: str,
        user_id: str = "api_user",
        model: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> dict:
        """Ask a question using agentic RAG.

        :param query: User question
        :param user_id: User identifier for tracing
        :param model: Optional model override
        :param top_k: Optional chunks-per-sub-question override
        :returns: Dictionary with answer, sources, reasoning steps, attempts and trace_id
        :raises ValueError: If query is empty
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        model_to_use = model or self.graph_config.model or self.graph_config.settings.nvidia_nim.model
        top_k_to_use = top_k or self.graph_config.top_k

        logger.info("Starting Agentic RAG request: %r (model=%s, top_k=%d)", query, model_to_use, top_k_to_use)

        log_metadata = {
            "env": self.graph_config.settings.environment,
            "service": "agentic_rag",
            "top_k": top_k_to_use,
            "model": model_to_use,
        }
        if not (self.langfuse_tracer and self.langfuse_tracer.client):
            return await self._run_workflow(query, model_to_use, top_k_to_use, user_id, None, None)

        try:
            with self.langfuse_tracer.trace_rag_request(
                name="agentic_rag_request",
                query=query,
                user_id=user_id,
                session_id=f"session_{user_id}",
                metadata=log_metadata,
            ) as trace_obj:
                if trace_obj is None:
                    return await self._run_workflow(query, model_to_use, top_k_to_use, user_id, None, None)
                trace_id = self.langfuse_tracer.get_trace_id()
                return await self._run_workflow(
                    query, model_to_use, top_k_to_use, user_id, trace_obj, trace_id
                )
        finally:
            self.langfuse_tracer.flush()

    async def _run_workflow(
        self,
        query: str,
        model_to_use: str,
        top_k: int,
        user_id: str,
        trace: Any,
        trace_id: Optional[str],
    ) -> dict:
        """Execute the graph and turn its final state into the response."""
        start_time = time.time()
        started_perf = time.perf_counter()
        try:
            state_input = {
                "messages": [HumanMessage(content=query)],
                "original_query": None,
                "sub_questions": [],
                "weak_questions": [],
                "retrieval_attempts": 0,
                "guardrail_result": None,
                "routing_decision": None,
                "retrieved": [],
                "relevant_hits": [],
                "relevant_sources": [],
                "grading_results": [],
                "rewritten_query": None,
                "answer_generation_failed": False,
                "search_degraded": False,
                "budget_exhausted": False,
                "metadata": {},
            }
            timeout_seconds = self.graph_config.settings.agentic.timeout_seconds
            runtime_context = Context(
                search_service=self.search_service,
                nvidia_nim_client=self.nvidia_nim,
                langfuse_tracer=self.langfuse_tracer,
                trace=trace,
                langfuse_enabled=self.langfuse_tracer is not None and getattr(self.langfuse_tracer, "client", None) is not None,
                model_name=model_to_use,
                temperature=self.graph_config.temperature,
                top_k=top_k,
                max_retrieval_attempts=self.graph_config.max_retrieval_attempts,
                guardrail_threshold=self.graph_config.guardrail_threshold,
                max_sub_questions=self.graph_config.max_sub_questions,
                rerank_threshold=self.graph_config.rerank_threshold,
                deadline=time.monotonic() + timeout_seconds,
            )
            config = {"thread_id": f"user_{user_id}_session_{int(time.time())}"}

            result = await self.graph.ainvoke(state_input, config=config, context=runtime_context)
            execution_time = time.time() - start_time

            answer = self._extract_answer(result)
            sources = self._extract_sources(result)
            reasoning_steps = self._reasoning_steps(result)
            retrieval_attempts = result.get("retrieval_attempts", 0)
            answer_generation_failed = bool(result.get("answer_generation_failed", False))
            search_degraded = bool(result.get("search_degraded", False))
            budget_exhausted = bool(result.get("budget_exhausted", False))
            if budget_exhausted:
                AGENTIC_DEADLINE_EXCEEDED_TOTAL.inc()
            degraded = answer_generation_failed or search_degraded

            if trace:
                trace.update(
                    output={
                        "answer": answer,
                        "sources_count": len(sources),
                        "retrieval_attempts": retrieval_attempts,
                        "reasoning_steps": reasoning_steps,
                        "answer_generation_failed": answer_generation_failed,
                        "budget_exhausted": budget_exhausted,
                        "execution_time": execution_time,
                    }
                )

            logger.info(
                "Agentic RAG done in %.2fs: %d source(s), %d attempt(s), %d answer char(s)",
                execution_time,
                len(sources),
                retrieval_attempts,
                len(answer),
            )
            guardrail = result.get("guardrail_result")
            return {
                "query": query,
                "answer": answer,
                "sources": sources,
                "hits": result.get("retrieved") or [],
                "reasoning_steps": reasoning_steps,
                "retrieval_attempts": retrieval_attempts,
                "rewritten_query": result.get("rewritten_query"),
                "execution_time": execution_time,
                "guardrail_score": guardrail.score if guardrail else None,
                "answer_generation_failed": answer_generation_failed,
                "degraded": degraded,
                "trace_id": trace_id,
            }
        except Exception as exc:
            logger.exception("Error in workflow execution: %s", exc)
            if trace:
                trace.update(output={"error": str(exc)}, level="ERROR")
            raise
        finally:
            AGENTIC_REQUEST_DURATION_SECONDS.observe(
                max(0.0, time.perf_counter() - started_perf)
            )

    @staticmethod
    def _extract_answer(result: dict) -> str:
        """Last message content, or a placeholder."""
        messages = result.get("messages", [])
        if not messages:
            return "No answer generated."
        final = messages[-1]
        return final.content if hasattr(final, "content") else str(final)

    @staticmethod
    def _extract_sources(result: dict) -> List[str]:
        """Cited URLs, deduplicated in order. Only stored URLs are ever cited."""
        urls: List[str] = []
        for source in result.get("relevant_sources") or []:
            url = getattr(source, "url", None)
            if url is None and isinstance(source, dict):
                url = source.get("url")
            if url and url not in urls:
                urls.append(url)
        return urls

    @staticmethod
    def _reasoning_steps(result: dict) -> List[str]:
        """Human-readable summary of what the graph did."""
        steps: List[str] = []
        guardrail = result.get("guardrail_result")
        if guardrail:
            steps.append(f"Scope check: score {guardrail.score} - {guardrail.reason}")
        sub_questions = result.get("sub_questions") or []
        if sub_questions:
            steps.append("Searched: " + "; ".join(sub_questions))
        steps.append(f"Retrieval rounds: {result.get('retrieval_attempts', 0)}")
        graded = result.get("grading_results") or []
        kept = result.get("relevant_hits") or []
        if graded:
            steps.append(f"Graded {len(graded)} chunk(s), kept {len(kept)} above the rerank threshold")
        return steps

    def get_graph_structure(self) -> str:
        """ASCII diagram of the workflow graph."""
        try:
            return self.graph.get_graph().draw_ascii()
        except Exception as exc:  # noqa: BLE001 - a diagram is never worth a crash
            logger.warning("Could not generate graph structure: %s", exc)
            return "Graph structure unavailable"
