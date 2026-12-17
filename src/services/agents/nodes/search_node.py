import asyncio
import logging
import time
from typing import Any, Dict, List

from langgraph.runtime import Runtime

from ..context import Context
from ..state import AgentState
from .utils import get_latest_query

logger = logging.getLogger(__name__)


def _key(hit: Dict[str, Any]) -> str:
    return str(hit.get("id") or hit.get("content_url") or hit.get("chunk_text", "")[:80])


def _end_search_span(context: Context, span, *, started: float, result=None, error: str = "") -> None:
    """Record latency, confidence and the estimated Modal cost on the search span."""
    tracer = context.langfuse_tracer
    if not tracer or not span:
        return
    metadata: Dict[str, Any] = {"latency_ms": round((time.perf_counter() - started) * 1000, 1)}
    output: Dict[str, Any] = {}
    if error:
        output["error"] = error
    if result is not None:
        output.update(
            {
                "hits": len(result.hits),
                "degraded": result.degraded,
                "confidence": result.confidence,
            }
        )
        metadata["modal_seconds"] = result.modal_seconds
        metadata["modal_cost_usd"] = result.modal_cost_usd
    tracer.update_span(
        span,
        output=output or None,
        metadata=metadata,
        level="ERROR" if error else None,
        status_message=error[:500] if error else None,
    )


async def ainvoke_search_step(
    state: AgentState,
    runtime: Runtime[Context],
) -> Dict[str, Any]:
    """Search every sub-question together through the shared SearchService.

    The service balances the merged results across companies, so this node only
    deduplicates against earlier rounds and records which questions came back
    empty or low-confidence. Those are retried once, and only those. When the
    request deadline has passed, the search is skipped so the request can still
    return a graceful fallback.
    """
    questions = state.get("sub_questions") or [
        state.get("original_query") or get_latest_query(state["messages"])
    ]
    retrieved: List[Dict[str, Any]] = list(state.get("retrieved") or [])
    seen = {_key(hit) for hit in retrieved}
    context = runtime.context
    if state.get("budget_exhausted") or context.budget_expired():
        logger.warning("Search skipped: agentic request budget exhausted")
        return {
            "retrieved": retrieved,
            "weak_questions": [],
            "budget_exhausted": True,
        }

    span = None
    if context.langfuse_enabled and context.langfuse_tracer:
        span = context.langfuse_tracer.create_span(
            context.trace,
            name="search_retrieval",
            input_data={"queries": questions, "top_k": context.top_k},
        )
    started = time.perf_counter()
    try:
        search_call = asyncio.to_thread(
            context.search_service.search, questions, context.top_k
        )
        remaining = context.remaining_seconds()
        if remaining is not None:
            result = await asyncio.wait_for(search_call, timeout=remaining)
        else:
            result = await search_call
    except asyncio.TimeoutError:
        logger.warning("Search stopped at the agentic request budget")
        _end_search_span(context, span, started=started, error="request budget exhausted")
        return {
            "retrieved": retrieved,
            "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
            "weak_questions": [],
            "search_degraded": bool(state.get("search_degraded", False)),
            "budget_exhausted": True,
        }
    except Exception as exc:  # noqa: BLE001 - one bad call must not kill the request
        logger.warning("Search failed for %d question(s): %s", len(questions), exc)
        _end_search_span(context, span, started=started, error=str(exc))
        return {
            "retrieved": retrieved,
            "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
            "weak_questions": list(questions),
            "search_degraded": True,
        }
    _end_search_span(context, span, started=started, result=result)

    fresh = [hit for hit in result.hits if _key(hit) not in seen]
    seen.update(_key(hit) for hit in fresh)
    retrieved.extend(fresh)

    if result.groups:
        weak = [group.query for group in result.groups if not group.hits or group.confidence == "low"]
    else:  # a service without per-question detail can only report the whole result
        weak = list(questions) if not result.hits or result.confidence == "low" else []

    logger.info(
        "Search %d question(s): %d hit(s), %d new, weak=%d, confidence=%s",
        len(questions),
        len(result.hits),
        len(fresh),
        len(weak),
        result.confidence,
    )
    return {
        "retrieved": retrieved,
        "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
        "weak_questions": weak,
        "search_degraded": bool(state.get("search_degraded", False)) or result.degraded,
    }
