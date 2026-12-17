import logging
from typing import Dict, List

from langgraph.runtime import Runtime

from ..context import Context
from ..prompts import SPLIT_QUESTIONS_PROMPT, SPLIT_QUESTIONS_PROMPT_VERSION
from ..state import AgentState
from .utils import (
    RequestBudgetExceededError,
    generate_traced,
    get_latest_query,
    parse_question_lines,
)

logger = logging.getLogger(__name__)


async def ainvoke_split_questions_step(
    state: AgentState,
    runtime: Runtime[Context],
) -> Dict[str, object]:
    """Split a broad question into at most max_sub_questions search queries.

    A failing LLM falls back to searching the original question.
    """
    query = state.get("original_query") or get_latest_query(state["messages"])
    if state.get("budget_exhausted") or runtime.context.budget_expired():
        logger.warning("Question splitting skipped: agentic request budget exhausted")
        return {
            "original_query": query,
            "sub_questions": [query],
            "weak_questions": [],
            "budget_exhausted": True,
        }
    questions: List[str] = []
    try:
        raw = await generate_traced(
            runtime,
            operation="split_questions",
            prompt=SPLIT_QUESTIONS_PROMPT.format(
                question=query, max_questions=runtime.context.max_sub_questions
            ),
            prompt_version=SPLIT_QUESTIONS_PROMPT_VERSION,
            temperature=0.0,
        )
        questions = parse_question_lines(raw, runtime.context.max_sub_questions)
    except RequestBudgetExceededError as exc:
        logger.warning("Question splitting skipped at request budget: %s", exc)
        return {
            "original_query": query,
            "sub_questions": [query],
            "weak_questions": [],
            "budget_exhausted": True,
        }
    except Exception as exc:  # noqa: BLE001 - one question is always a valid plan
        logger.warning("Question splitting failed, searching as-is: %s", exc)

    if not questions:
        questions = [query]
    logger.info("Search plan (%d): %s", len(questions), questions)
    return {"original_query": query, "sub_questions": questions, "weak_questions": []}
