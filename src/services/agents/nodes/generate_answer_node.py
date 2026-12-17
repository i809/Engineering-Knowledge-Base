import logging
from typing import Any, Dict, List

from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime
from src.observability.metrics import AGENTIC_ANSWER_GENERATION_FAILED_TOTAL

from ..context import Context
from ..models import SourceItem
from ..prompts import (
    GENERATE_ANSWER_PROMPT,
    GENERATE_ANSWER_PROMPT_VERSION,
    NO_ANSWER_SENTINEL,
)
from ..state import AgentState
from .utils import (
    RequestBudgetExceededError,
    context_and_sources,
    generate_traced,
    get_latest_query,
)

logger = logging.getLogger(__name__)

NO_GOOD_SOURCE = (
    "I could not find a good source in the knowledge base for that question. "
    "Try adding a source with /add, or rephrasing the question."
)
BUDGET_EXHAUSTED = "The request timed out before an answer could be generated."


def _fallback_answer(message: str, sources: List[SourceItem]) -> str:
    if not sources:
        return message
    links = "\n".join(f"- {source.url}" for source in sources)
    return f"{message} Sources that may help:\n{links}"


def _is_no_answer(answer: str) -> bool:
    """The prompt asks for NO_ANSWER alone; tolerate quotes, case and a trailing period."""
    cleaned = answer.strip().strip("\"'`").rstrip(".").strip()
    return cleaned.upper() == NO_ANSWER_SENTINEL


async def ainvoke_generate_answer_step(
    state: AgentState,
    runtime: Runtime[Context],
) -> Dict[str, Any]:
    """Answer the original question from the graded chunks, with numbered citations.

    Sources are built from stored document URLs only. If the LLM reports the
    excerpts do not answer the question (NO_ANSWER), the no-good-source message
    is returned with no citations. If the LLM fails, the sources are still
    returned so the user has something to follow.
    """
    question = state.get("original_query") or get_latest_query(state["messages"])
    hits = state.get("relevant_hits") or []

    if state.get("budget_exhausted") or runtime.context.budget_expired():
        _, sources = context_and_sources(hits)
        AGENTIC_ANSWER_GENERATION_FAILED_TOTAL.inc()
        logger.warning("Answer generation skipped: request budget exhausted")
        return {
            "messages": [AIMessage(content=_fallback_answer(BUDGET_EXHAUSTED, sources))],
            "relevant_sources": sources,
            "answer_generation_failed": True,
            "budget_exhausted": True,
        }

    if not hits:
        logger.info("No relevant chunks: answering with the no-good-source message")
        return {
            "messages": [AIMessage(content=NO_GOOD_SOURCE)],
            "relevant_sources": [],
            "answer_generation_failed": False,
        }

    context, sources = context_and_sources(hits)
    try:
        answer = await generate_traced(
            runtime,
            operation="generate_answer",
            prompt=GENERATE_ANSWER_PROMPT.format(context=context, question=question),
            prompt_version=GENERATE_ANSWER_PROMPT_VERSION,
            temperature=runtime.context.temperature,
        )
        answer = (answer or "").strip()
        if _is_no_answer(answer):
            logger.info("LLM reported the retrieved knowledge does not answer the question")
            return {
                "messages": [AIMessage(content=NO_GOOD_SOURCE)],
                "relevant_sources": [],
                "answer_generation_failed": False,
            }
        if not answer:
            raise ValueError("empty answer")
    except RequestBudgetExceededError as exc:
        AGENTIC_ANSWER_GENERATION_FAILED_TOTAL.inc()
        logger.error("Answer generation ran out of request budget, returning sources only: %s", exc)
        return {
            "messages": [AIMessage(content=_fallback_answer(BUDGET_EXHAUSTED, sources))],
            "relevant_sources": sources,
            "answer_generation_failed": True,
            "budget_exhausted": True,
        }
    except Exception as exc:  # noqa: BLE001 - sources are the floor, never lose them
        AGENTIC_ANSWER_GENERATION_FAILED_TOTAL.inc()
        if runtime.context.budget_expired():
            logger.error("Answer generation crossed the request budget, returning sources only: %s", exc)
            return {
                "messages": [AIMessage(content=_fallback_answer(BUDGET_EXHAUSTED, sources))],
                "relevant_sources": sources,
                "answer_generation_failed": True,
                "budget_exhausted": True,
            }
        logger.error("Answer generation failed, returning sources only: %s", exc)
        answer = _fallback_answer("The LLM is unavailable right now.", sources)
        return {
            "messages": [AIMessage(content=answer)],
            "relevant_sources": sources,
            "answer_generation_failed": True,
        }

    logger.info("Generated answer of %d characters from %d source(s)", len(answer), len(sources))
    return {
        "messages": [AIMessage(content=answer)],
        "relevant_sources": sources,
        "answer_generation_failed": False,
    }
