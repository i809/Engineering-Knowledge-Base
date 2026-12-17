import logging
from typing import Any, Dict, Literal

from langgraph.runtime import Runtime

from ..context import Context
from ..models import GuardrailScoring
from ..prompts import GUARDRAIL_PROMPT, GUARDRAIL_PROMPT_VERSION
from ..state import AgentState
from .utils import (
    RequestBudgetExceededError,
    generate_traced,
    get_latest_query,
    parse_json_object,
)

logger = logging.getLogger(__name__)


def continue_after_guardrail(
    state: AgentState, runtime: Runtime[Context]
) -> Literal["continue", "out_of_scope"]:
    """Route on the scope score: continue at or above the threshold, else out of scope."""
    guardrail_result = state.get("guardrail_result")
    if not guardrail_result:
        logger.warning("No guardrail result found, defaulting to continue")
        return "continue"

    score = guardrail_result.score
    threshold = runtime.context.guardrail_threshold
    logger.info("Guardrail score: %s, threshold: %s", score, threshold)
    return "continue" if score >= threshold else "out_of_scope"


async def ainvoke_guardrail_step(
    state: AgentState,
    runtime: Runtime[Context],
) -> Dict[str, Any]:
    """Ask the LLM to score the query's scope.

    A failing or unparsable LLM lets the query through (score 100) and logs it:
    a search that might find nothing is better than refusing everything while
    the LLM is down. If the request budget is already spent, the scope check is
    skipped and no LLM call is made.
    """
    query = state.get("original_query") or get_latest_query(state["messages"])
    if state.get("budget_exhausted") or runtime.context.budget_expired():
        logger.warning("Guardrail skipped: agentic request budget exhausted")
        result = GuardrailScoring(score=100, reason="scope check skipped: request budget exhausted")
        return {"guardrail_result": result, "budget_exhausted": True}
    try:
        raw = await generate_traced(
            runtime,
            operation="guardrail",
            prompt=GUARDRAIL_PROMPT.format(question=query),
            prompt_version=GUARDRAIL_PROMPT_VERSION,
            temperature=0.0,
        )
        data = parse_json_object(raw)
        result = GuardrailScoring(score=int(data["score"]), reason=str(data.get("reason", "")))
    except RequestBudgetExceededError as exc:
        logger.warning("Guardrail skipped at request budget: %s", exc)
        result = GuardrailScoring(score=100, reason=f"scope check skipped: {exc}")
        return {"guardrail_result": result, "budget_exhausted": True}
    except Exception as exc:  # noqa: BLE001 - never block the whole request on the scope check
        logger.warning("Guardrail LLM failed, letting the query through: %s", exc)
        result = GuardrailScoring(score=100, reason=f"scope check unavailable: {exc}")

    logger.info("Guardrail result - score: %s, reason: %s", result.score, result.reason)
    return {"guardrail_result": result}
