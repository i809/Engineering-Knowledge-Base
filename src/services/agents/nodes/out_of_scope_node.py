import logging
from typing import Any, Dict

from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime

from ..context import Context
from ..state import AgentState
from .utils import get_latest_query

logger = logging.getLogger(__name__)


async def ainvoke_out_of_scope_step(
    state: AgentState,
    runtime: Runtime[Context],
) -> Dict[str, Any]:
    """Explain the knowledge base's domain when the scope check rejects a question."""
    question = state.get("original_query") or get_latest_query(state["messages"])
    answer = (
        "I can only help with engineering knowledge: technical blogs, documentation, "
        "system design and research notes from software and AI companies.\n\n"
        f'Your question: "{question}"\n\n'
        "If you have an engineering question, ask it directly, or add a source with /add."
    )
    logger.info("Responding with the out-of-scope message")
    return {"messages": [AIMessage(content=answer)]}
