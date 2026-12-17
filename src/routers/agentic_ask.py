import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from src.auth import require_reader
from src.dependencies import AgenticRAGDep, KnowledgeRepoDep, LangfuseDep
from src.schemas.api.ask import AgenticAskResponse, AskRequest, FeedbackRequest, FeedbackResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["agentic-rag"], dependencies=[Depends(require_reader)])


@router.post("/ask-agentic", response_model=AgenticAskResponse)
async def ask_agentic(
    request: AskRequest,
    agentic_rag: AgenticRAGDep,
) -> AgenticAskResponse:
    """
    Agentic RAG endpoint with intelligent retrieval and query refinement.

    Features:
    - Decides if retrieval is needed
    - Grades document relevance
    - Rewrites queries if needed
    - Provides reasoning transparency

    The agent will automatically:
    1. Determine if the question requires research paper retrieval
    2. If needed, search for relevant papers
    3. Grade retrieved documents for relevance
    4. Rewrite the query if documents aren't relevant
    5. Generate an answer with citations

    Args:
        request: Question and parameters
        agentic_rag: Injected agentic RAG service

    Returns:
        Answer with sources and reasoning steps

    Raises:
        HTTPException: If processing fails
    """
    try:
        result = await agentic_rag.ask(
            query=request.query,
            model=request.model,
            top_k=request.top_k,
        )

        answer_generation_failed = bool(result.get("answer_generation_failed", False))
        return AgenticAskResponse(
            query=result["query"],
            answer=result["answer"],
            sources=result.get("sources", []),
            chunks_used=request.top_k,
            search_mode="hybrid" if request.use_hybrid else "bm25",
            degraded=bool(result.get("degraded", False)) or answer_generation_failed,
            reasoning_steps=result.get("reasoning_steps", []),
            retrieval_attempts=result.get("retrieval_attempts", 0),
            rewritten_query=result.get("rewritten_query"),
            trace_id=result.get("trace_id"),
            answer_generation_failed=answer_generation_failed,
        )

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception:
        logger.exception("Error processing agentic question")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    request: FeedbackRequest,
    langfuse_tracer: LangfuseDep,
    knowledge_repo: KnowledgeRepoDep,
) -> FeedbackResponse:
    """
    Submit user feedback for an agentic RAG response.

    The rating is always stored in PostgreSQL, so feedback survives a Langfuse
    outage and low ratings can be turned into evaluation tasks later. Sending the
    score to Langfuse is best effort: a trace-service failure is logged, not
    returned, because the rating itself was saved.

    Args:
        request: Feedback data including trace_id, score, and optional comment
        langfuse_tracer: Injected Langfuse tracer service
        knowledge_repo: Injected knowledge repository

    Returns:
        FeedbackResponse indicating success or failure
    """
    try:
        await run_in_threadpool(
            knowledge_repo.add_feedback,
            score=request.score,
            trace_id=request.trace_id,
            comment=request.comment,
            question=request.question,
            answer=request.answer,
            sources=request.sources,
            interface="api",
        )
    except Exception:
        logger.exception("Could not store feedback")
        raise HTTPException(status_code=500, detail="Could not store feedback")

    if langfuse_tracer and getattr(langfuse_tracer, "client", None):
        try:
            success = await run_in_threadpool(
                langfuse_tracer.submit_feedback,
                trace_id=request.trace_id,
                score=request.score,
                comment=request.comment,
            )
            if success:
                await run_in_threadpool(langfuse_tracer.flush)
        except Exception as exc:  # noqa: BLE001 - the rating is already stored
            logger.warning("Could not send feedback to Langfuse: %s", exc)

    return FeedbackResponse(success=True, message="Feedback recorded successfully")
