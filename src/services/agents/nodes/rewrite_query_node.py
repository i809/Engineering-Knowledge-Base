import logging
from typing import Any, Dict, List

from langgraph.runtime import Runtime

from ..context import Context
from ..prompts import REWRITE_PROMPT, REWRITE_PROMPT_VERSION
from ..state import AgentState
from .utils import RequestBudgetExceededError, generate_traced

logger = logging.getLogger(__name__)


async def ainvoke_rewrite_query_step(
    state: AgentState,
    runtime: Runtime[Context],
) -> Dict[str, Any]:
    """Rewrite the weak sub-questions so the next search round targets them.

    Only the rewritten questions are searched next (they replace sub_questions).
    An LLM failure falls back to the original question plus engineering keywords.
    """
    weak: List[str] = state.get("weak_questions") or []
    if not weak:
        return {"sub_questions": [], "weak_questions": []}
    if state.get("budget_exhausted") or runtime.context.budget_expired():
        logger.warning("Query rewrite skipped: agentic request budget exhausted")
        return {"sub_questions": [], "weak_questions": [], "budget_exhausted": True}

    rewritten: List[str] = []
    for question in weak:
        try:
            raw = await generate_traced(
                runtime,
                operation="rewrite_query",
                prompt=REWRITE_PROMPT.format(question=question),
                prompt_version=REWRITE_PROMPT_VERSION,
                temperature=0.3,
            )
            text = raw.strip().splitlines()[0].strip().strip('"') if raw.strip() else ""
        except RequestBudgetExceededError as exc:
            logger.warning("Query rewrite stopped at request budget: %s", exc)
            return {
                "sub_questions": rewritten,
                "weak_questions": [],
                "rewritten_query": rewritten[0] if rewritten else None,
                "budget_exhausted": True,
            }
        except Exception as exc:  # noqa: BLE001 - retry with a keyword fallback instead
            logger.warning("Query rewrite failed for %r: %s", question, exc)
            text = ""
        rewritten.append(text or f"{question} engineering blog documentation")

    logger.info("Rewritten %d weak question(s): %s", len(rewritten), rewritten)
    return {
        "sub_questions": rewritten,
        "weak_questions": [],
        "rewritten_query": rewritten[0],
    }
