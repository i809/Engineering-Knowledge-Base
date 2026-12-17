"""Agent graph nodes: scope check, splitting, search, grading, retry, answer.

No network: the LLM is an AsyncMock and search is a fake, invoked through a
real Runtime-like namespace. Live LLM quality is not tested here.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from src.services.agents.context import Context
from src.services.agents.nodes import (
    ainvoke_generate_answer_step,
    ainvoke_grade_documents_step,
    ainvoke_guardrail_step,
    ainvoke_out_of_scope_step,
    ainvoke_rewrite_query_step,
    ainvoke_search_step,
    ainvoke_split_questions_step,
    continue_after_guardrail,
)
from src.services.nvidia_nim.client import LLMResult
from src.services.search.service import QueryResult, SearchResult


def runtime(search=None, nim=None, **overrides):
    return SimpleNamespace(
        context=Context(
            search_service=search or MagicMock(),
            nvidia_nim_client=nim or MagicMock(),
            **overrides,
        )
    )


def nim_returning(text):
    nim = MagicMock()
    nim.generate_with_usage = AsyncMock(return_value=LLMResult(text=text, model="test-model"))
    return nim


def nim_failing(exc=RuntimeError("LLM down")):
    nim = MagicMock()
    nim.generate_with_usage = AsyncMock(side_effect=exc)
    return nim


def hit(id_="c1", url="https://cerebras.ai/blog/a", rerank=0.9, text="Wafer-scale memory cuts latency."):
    return {
        "id": id_,
        "chunk_text": text,
        "title": "Scaling inference",
        "source_domain": "cerebras.ai",
        "content_url": url,
        "rerank_score": rerank,
    }


def question_state(query="How do I cut latency?"):
    return {"messages": [HumanMessage(content=query)]}


# --- guardrail ------------------------------------------------------------------

async def test_guardrail_parses_a_json_score():
    rt = runtime(nim=nim_returning('{"score": 85, "reason": "engineering topic"}'))
    result = await ainvoke_guardrail_step(question_state(), rt)

    guardrail = result["guardrail_result"]
    assert guardrail.score == 85
    assert continue_after_guardrail({"guardrail_result": guardrail}, rt) == "continue"


async def test_guardrail_rejects_off_topic_questions():
    rt = runtime(nim=nim_returning('{"score": 10, "reason": "cooking"}'))
    result = await ainvoke_guardrail_step(question_state("best pasta?"), rt)

    assert continue_after_guardrail(result, rt) == "out_of_scope"


async def test_guardrail_accepts_json_inside_a_code_fence():
    rt = runtime(nim=nim_returning('```json\n{"score": 70, "reason": "ok"}\n```'))
    result = await ainvoke_guardrail_step(question_state(), rt)

    assert result["guardrail_result"].score == 70


async def test_guardrail_llm_failure_lets_the_query_through():
    rt = runtime(nim=nim_failing())
    result = await ainvoke_guardrail_step(question_state(), rt)

    assert continue_after_guardrail(result, rt) == "continue"
    # the failure is recorded in the reason the node returns
    assert "scope check unavailable" in result["guardrail_result"].reason


async def test_guardrail_garbage_output_lets_the_query_through():
    rt = runtime(nim=nim_returning("I cannot answer that"))
    result = await ainvoke_guardrail_step(question_state(), rt)

    assert continue_after_guardrail(result, rt) == "continue"


# --- splitting ------------------------------------------------------------------

async def test_split_keeps_up_to_four_clean_questions():
    nim = nim_returning("1. What is wafer-scale?\n2. How does it cut latency?\n3. Cost?\n4. Power?\n5. Cooling?\n")
    result = await ainvoke_split_questions_step(question_state(), runtime(nim=nim, max_sub_questions=4))

    assert result["sub_questions"] == [
        "What is wafer-scale?",
        "How does it cut latency?",
        "Cost?",
        "Power?",
    ]


async def test_split_falls_back_to_the_original_question_on_failure():
    result = await ainvoke_split_questions_step(question_state("How do I cut latency?"), runtime(nim=nim_failing()))

    assert result["sub_questions"] == ["How do I cut latency?"]


async def test_split_falls_back_when_the_llm_returns_nothing():
    result = await ainvoke_split_questions_step(question_state("q"), runtime(nim=nim_returning("  \n")))

    assert result["sub_questions"] == ["q"]


# --- search ---------------------------------------------------------------------

async def test_search_runs_all_sub_questions_in_one_balanced_call():
    search = MagicMock()
    search.search.return_value = SearchResult(
        hits=[hit("c1"), hit("c2")],
        confidence="ok",
        groups=[
            QueryResult(query="a", hits=[hit("c1")], confidence="ok"),
            QueryResult(query="b", hits=[hit("c2")], confidence="ok"),
        ],
    )
    state = {**question_state(), "sub_questions": ["a", "b"], "retrieval_attempts": 0}

    result = await ainvoke_search_step(state, runtime(search=search))

    search.search.assert_called_once_with(["a", "b"], 3)
    assert [h["id"] for h in result["retrieved"]] == ["c1", "c2"]
    assert result["retrieval_attempts"] == 1
    assert result["weak_questions"] == []


async def test_search_marks_empty_or_low_confidence_questions_as_weak():
    search = MagicMock()
    search.search.return_value = SearchResult(
        hits=[hit("c1")],
        confidence="low",
        groups=[
            QueryResult(query="a", hits=[], confidence="unknown"),
            QueryResult(query="b", hits=[hit("c1")], confidence="low"),
        ],
    )
    state = {**question_state(), "sub_questions": ["a", "b"], "retrieval_attempts": 0}

    result = await ainvoke_search_step(state, runtime(search=search))

    assert result["weak_questions"] == ["a", "b"]


# --- grading --------------------------------------------------------------------

def hit_state(hits, attempts=1):
    return {**question_state(), "retrieved": hits, "retrieval_attempts": attempts}


async def test_grade_keeps_only_chunks_above_the_rerank_threshold():
    state = hit_state([hit("c1", rerank=0.9), hit("c2", rerank=0.2)])

    result = await ainvoke_grade_documents_step(state, runtime(rerank_threshold=0.3))

    assert [h["id"] for h in result["relevant_hits"]] == ["c1"]
    assert len(result["grading_results"]) == 2
    assert result["routing_decision"] == "generate_answer"


async def test_grade_routes_to_rewrite_when_nothing_is_relevant_yet():
    state = hit_state([hit("c1", rerank=0.1)], attempts=1)

    result = await ainvoke_grade_documents_step(
        state, runtime(rerank_threshold=0.3, max_retrieval_attempts=2)
    )

    assert result["routing_decision"] == "rewrite_query"


async def test_grade_answers_instead_of_retrying_forever():
    state = hit_state([hit("c1", rerank=0.1)], attempts=2)

    result = await ainvoke_grade_documents_step(
        state, runtime(rerank_threshold=0.3, max_retrieval_attempts=2)
    )

    assert result["routing_decision"] == "generate_answer"


async def test_grade_without_rerank_scores_keeps_the_rrf_hits():
    """Degraded search (no reranker) must not throw away every result."""
    state = hit_state([{**hit("c1"), "rerank_score": None}])

    result = await ainvoke_grade_documents_step(state, runtime(rerank_threshold=0.3))

    assert [h["id"] for h in result["relevant_hits"]] == ["c1"]


# --- rewrite --------------------------------------------------------------------

async def test_rewrite_rewrites_only_the_weak_questions():
    nim = nim_returning("wafer-scale memory latency engineering")
    state = {
        **question_state(),
        "sub_questions": ["good question", "weak one"],
        "weak_questions": ["weak one"],
    }

    result = await ainvoke_rewrite_query_step(state, runtime(nim=nim))

    assert result["sub_questions"] == ["wafer-scale memory latency engineering"]
    assert result["rewritten_query"] == "wafer-scale memory latency engineering"
    nim.generate_with_usage.assert_awaited_once()
    assert "weak one" in nim.generate_with_usage.call_args.args[0]


async def test_rewrite_falls_back_to_keywords_on_llm_failure():
    state = {
        **question_state(),
        "sub_questions": ["weak one"],
        "weak_questions": ["weak one"],
    }

    result = await ainvoke_rewrite_query_step(state, runtime(nim=nim_failing()))

    assert result["sub_questions"][0].startswith("weak one")
    assert "engineering" in result["sub_questions"][0]


# --- answer ---------------------------------------------------------------------

async def test_generate_answers_with_numbered_citations():
    nim = nim_returning("Use wafer-scale memory. [1] The blog explains it [2].")
    state = {
        **question_state("How do I cut latency?"),
        "original_query": "How do I cut latency?",
        "relevant_hits": [
            hit("c1", url="https://cerebras.ai/blog/a"),
            hit("c2", url="https://cerebras.ai/blog/b"),
            hit("c3", url="https://cerebras.ai/blog/a"),
        ],
    }

    result = await ainvoke_generate_answer_step(state, runtime(nim=nim))

    prompt = nim.generate_with_usage.call_args.args[0]
    assert "[1]" in prompt and "[2]" in prompt
    # the third chunk shares [1]'s URL, so it is cited as [1] too
    assert prompt.count("[1] Source: https://cerebras.ai/blog/a") == 2
    assert "[2] Source: https://cerebras.ai/blog/b" in prompt
    assert result["messages"][0].content == "Use wafer-scale memory. [1] The blog explains it [2]."
    assert result["answer_generation_failed"] is False
    # one source entry per unique stored URL, in citation order
    assert [s.url for s in result["relevant_sources"]] == [
        "https://cerebras.ai/blog/a",
        "https://cerebras.ai/blog/b",
    ]


async def test_generate_without_hits_says_no_good_source_was_found():
    nim = nim_returning("should not be called")
    state = {**question_state(), "original_query": "How do I cut latency?", "relevant_hits": []}

    result = await ainvoke_generate_answer_step(state, runtime(nim=nim))

    answer = result["messages"][0].content.lower()
    assert "no good source" in answer or "could not find" in answer
    nim.generate_with_usage.assert_not_awaited()
    assert result["relevant_sources"] == []


@pytest.mark.parametrize("sentinel", ["NO_ANSWER", " no_answer. ", '"NO_ANSWER"'])
async def test_generate_no_answer_sentinel_returns_no_good_source_and_no_citations(sentinel):
    nim = nim_returning(sentinel)
    state = {
        **question_state("Which database should we use?"),
        "original_query": "Which database should we use?",
        "relevant_hits": [hit("c1", url="https://cerebras.ai/blog/a")],
    }

    result = await ainvoke_generate_answer_step(state, runtime(nim=nim))

    assert result["messages"][0].content.startswith("I could not find a good source")
    assert result["relevant_sources"] == []


async def test_llm_steps_use_the_configured_budget_instead_of_small_caps():
    """A reasoning model spends reasoning tokens before the JSON or query line.

    Small per-node caps (120-300) truncate its output to empty content and make
    guardrail/splitting fail open. Let the configured NIM client set the budget.
    """
    guardrail = nim_returning('{"score": 85, "reason": "engineering"}')
    await ainvoke_guardrail_step(question_state(), runtime(nim=guardrail))
    assert "max_tokens" not in guardrail.generate_with_usage.call_args.kwargs

    splitter = nim_returning("What is latency?\nHow is memory used?")
    await ainvoke_split_questions_step(question_state(), runtime(nim=splitter))
    assert "max_tokens" not in splitter.generate_with_usage.call_args.kwargs

    rewriter = nim_returning("latency engineering")
    state = {
        **question_state(),
        "sub_questions": ["weak one"],
        "weak_questions": ["weak one"],
    }
    await ainvoke_rewrite_query_step(state, runtime(nim=rewriter))
    assert "max_tokens" not in rewriter.generate_with_usage.call_args.kwargs


def test_prompt_hardening_and_versions_cover_the_eval_failures():
    from src.services.agents.prompts import (
        GENERATE_ANSWER_PROMPT,
        GENERATE_ANSWER_PROMPT_VERSION,
        GUARDRAIL_PROMPT,
        GUARDRAIL_PROMPT_VERSION,
        NO_ANSWER_SENTINEL,
        SPLIT_QUESTIONS_PROMPT,
        SPLIT_QUESTIONS_PROMPT_VERSION,
    )

    assert GUARDRAIL_PROMPT_VERSION == "guardrail-v2"
    assert "sports" in GUARDRAIL_PROMPT and "World Cup" in GUARDRAIL_PROMPT
    assert "trivia" in GUARDRAIL_PROMPT
    assert SPLIT_QUESTIONS_PROMPT_VERSION == "split-questions-v2"
    assert '"vs"' in SPLIT_QUESTIONS_PROMPT and "trade-off" in SPLIT_QUESTIONS_PROMPT
    assert "both X and Y" in SPLIT_QUESTIONS_PROMPT
    assert GENERATE_ANSWER_PROMPT_VERSION == "generate-answer-v2"
    assert NO_ANSWER_SENTINEL in GENERATE_ANSWER_PROMPT


async def test_generate_llm_failure_still_returns_the_sources():
    from src.observability.metrics import REGISTRY

    before = (
        REGISTRY.get_sample_value("rag_agentic_answer_generation_failed_total") or 0.0
    )
    state = {
        **question_state("How do I cut latency?"),
        "original_query": "How do I cut latency?",
        "relevant_hits": [hit("c1", url="https://cerebras.ai/blog/a")],
    }

    result = await ainvoke_generate_answer_step(state, runtime(nim=nim_failing()))

    answer = result["messages"][0].content
    assert "https://cerebras.ai/blog/a" in answer
    assert [s.url for s in result["relevant_sources"]] == ["https://cerebras.ai/blog/a"]
    assert result["answer_generation_failed"] is True
    assert (
        REGISTRY.get_sample_value("rag_agentic_answer_generation_failed_total") or 0.0
    ) == before + 1


@pytest.mark.parametrize("answer", ["", "   \n"])
async def test_generate_empty_answer_is_marked_as_a_generation_failure(answer):
    state = {
        **question_state("How do I cut latency?"),
        "original_query": "How do I cut latency?",
        "relevant_hits": [hit("c1", url="https://cerebras.ai/blog/a")],
    }

    result = await ainvoke_generate_answer_step(state, runtime(nim=nim_returning(answer)))

    assert result["answer_generation_failed"] is True
    assert "https://cerebras.ai/blog/a" in result["messages"][0].content


# --- out of scope ---------------------------------------------------------------

async def test_out_of_scope_explains_the_engineering_domain():
    result = await ainvoke_out_of_scope_step(question_state("best pasta?"), runtime())

    answer = result["messages"][0].content.lower()
    assert "engineering" in answer
    assert "best pasta?" in answer


# --- request budget ---------------------------------------------------------------

def expired_budget():
    return time.monotonic() - 1.0


async def test_guardrail_split_and_rewrite_skip_llm_after_budget_exhaustion():
    nim = nim_returning('{"score": 90, "reason": "unused"}')
    rt = runtime(nim=nim, deadline=expired_budget())

    guardrail = await ainvoke_guardrail_step(question_state(), rt)
    split = await ainvoke_split_questions_step(question_state("q"), rt)
    rewrite = await ainvoke_rewrite_query_step(
        {**question_state(), "sub_questions": ["weak"], "weak_questions": ["weak"]},
        rt,
    )

    assert guardrail["budget_exhausted"] is True
    assert guardrail["guardrail_result"].score == 100
    assert split["sub_questions"] == ["q"]
    assert split["budget_exhausted"] is True
    assert rewrite["budget_exhausted"] is True
    nim.generate_with_usage.assert_not_awaited()


async def test_search_skips_modal_when_budget_is_already_exhausted():
    search = MagicMock()
    state = {
        **question_state(),
        "sub_questions": ["q"],
        "retrieved": [hit("c1")],
        "retrieval_attempts": 0,
    }

    result = await ainvoke_search_step(state, runtime(search=search, deadline=expired_budget()))

    search.search.assert_not_called()
    assert result["budget_exhausted"] is True
    assert [h["id"] for h in result["retrieved"]] == ["c1"]


@pytest.mark.parametrize(
    "overrides",
    [{"budget_exhausted": True}, {"search_degraded": True}],
)
async def test_grade_does_not_start_a_rewrite_when_budget_or_search_is_degraded(overrides):
    state = {**hit_state([hit("c1", rerank=0.1)], attempts=1), **overrides}

    result = await ainvoke_grade_documents_step(
        state, runtime(rerank_threshold=0.3, max_retrieval_attempts=2)
    )

    assert result["routing_decision"] == "generate_answer"


async def test_generate_answer_budget_exhaustion_returns_sources_without_llm():
    nim = nim_returning("should not run")
    state = {
        **question_state("How do I cut latency?"),
        "original_query": "How do I cut latency?",
        "relevant_hits": [hit("c1", url="https://cerebras.ai/blog/a")],
        "budget_exhausted": True,
    }

    result = await ainvoke_generate_answer_step(state, runtime(nim=nim))

    nim.generate_with_usage.assert_not_awaited()
    assert "https://cerebras.ai/blog/a" in result["messages"][0].content
    assert result["answer_generation_failed"] is True
    assert result["budget_exhausted"] is True


async def test_generate_answer_deadline_timeout_returns_sources_only():
    async def slow_generate(*args, **kwargs):
        await asyncio.sleep(1.0)
        return LLMResult(text="too late", model="test-model")

    nim = MagicMock()
    nim.generate_with_usage = AsyncMock(side_effect=slow_generate)
    state = {
        **question_state("How do I cut latency?"),
        "original_query": "How do I cut latency?",
        "relevant_hits": [hit("c1", url="https://cerebras.ai/blog/a")],
    }
    started = time.monotonic()

    result = await ainvoke_generate_answer_step(
        state, runtime(nim=nim, deadline=time.monotonic() + 0.05)
    )

    assert time.monotonic() - started < 0.5
    assert "https://cerebras.ai/blog/a" in result["messages"][0].content
    assert result["answer_generation_failed"] is True
    assert result["budget_exhausted"] is True
