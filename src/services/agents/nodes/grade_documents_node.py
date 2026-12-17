import logging
from typing import Any, Dict, List

from langgraph.runtime import Runtime

from ..context import Context
from ..models import GradingResult
from ..state import AgentState

logger = logging.getLogger(__name__)


async def ainvoke_grade_documents_step(
    state: AgentState,
    runtime: Runtime[Context],
) -> Dict[str, Any]:
    """Grade each chunk by its rerank score against the configured threshold.

    Chunks that pass are accumulated in relevant_hits. Without a rerank score
    (degraded search) the RRF hits are kept: dropping every result would be
    worse than a possibly loose match. Routes to one retry when nothing is
    relevant yet, then answers (possibly with no good source).
    """
    threshold = runtime.context.rerank_threshold
    grading: Dict[str, GradingResult] = {
        str(g.document_id): g for g in state.get("grading_results") or []
    }
    relevant: List[Dict[str, Any]] = list(state.get("relevant_hits") or [])
    relevant_ids = {str(hit.get("id")) for hit in relevant}

    for hit in state.get("retrieved") or []:
        doc_id = str(hit.get("id"))
        score = hit.get("rerank_score")
        if score is None:
            is_relevant = True
            score = float(hit.get("score") or 0.0)
            reasoning = "no rerank score (degraded search): kept in RRF order"
        else:
            is_relevant = float(score) >= threshold
            reasoning = f"rerank {float(score):.3f} {'>=' if is_relevant else '<'} threshold {threshold}"
        grading[doc_id] = GradingResult(
            document_id=doc_id, is_relevant=is_relevant, score=float(score), reasoning=reasoning
        )
        if is_relevant and doc_id not in relevant_ids:
            relevant.append(hit)
            relevant_ids.add(doc_id)

    attempts = state.get("retrieval_attempts", 0)
    budget_exhausted = (
        bool(state.get("budget_exhausted")) or runtime.context.budget_expired()
    )
    search_degraded = bool(state.get("search_degraded"))
    if relevant:
        route = "generate_answer"
    elif budget_exhausted or search_degraded:
        route = "generate_answer"
    elif attempts < runtime.context.max_retrieval_attempts:
        route = "rewrite_query"
    else:
        route = "generate_answer"

    logger.info(
        "Graded %d chunk(s): %d relevant, routing to %s (round %d)",
        len(grading),
        len(relevant),
        route,
        attempts,
    )
    return {
        "grading_results": list(grading.values()),
        "relevant_hits": relevant,
        "routing_decision": route,
        "budget_exhausted": budget_exhausted,
    }
