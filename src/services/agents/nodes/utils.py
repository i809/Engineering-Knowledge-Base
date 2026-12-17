"""Helpers shared by the agent nodes."""

import asyncio
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage

from ..models import SourceItem

logger = logging.getLogger(__name__)


class RequestBudgetExceededError(RuntimeError):
    """The agentic request deadline left no time for another model operation."""


def _remaining_seconds(context: Any) -> Optional[float]:
    """Budget left on a Context, tolerating lightweight runtime fakes."""
    getter = getattr(context, "remaining_seconds", None)
    if callable(getter):
        return getter()
    deadline = getattr(context, "deadline", None)
    if deadline is None:
        return None
    return deadline - time.monotonic()


async def generate_traced(
    runtime: Any,
    *,
    operation: str,
    prompt: str,
    prompt_version: str,
    **kwargs: Any,
) -> str:
    """One traced LLM call: model, prompt version, latency and token usage.

    When the request has a deadline, the call is cancelled at the remaining
    budget instead of waiting for the LLM client's longer timeout. Tracing
    failures never break the call; the generation still runs and a missing span
    is simply absent from Langfuse.
    """
    context = runtime.context
    remaining = _remaining_seconds(context)
    if remaining is not None and remaining <= 0:
        raise RequestBudgetExceededError("agentic request budget exhausted")
    tracer = context.langfuse_tracer if context.langfuse_enabled else None
    generation = None
    started = time.perf_counter()
    if tracer:
        generation = tracer.create_generation(
            context.trace,
            name=f"{operation}_llm",
            model=context.model_name,
            input_data=prompt,
            prompt_version=prompt_version,
        )
    try:
        call = context.nvidia_nim_client.generate_with_usage(prompt, **kwargs)
        if remaining is not None:
            result = await asyncio.wait_for(call, timeout=remaining)
        else:
            result = await call
    except asyncio.TimeoutError as exc:
        error = RequestBudgetExceededError(
            "agentic request budget exhausted during LLM call"
        )
        if tracer and generation:
            tracer.update_generation(
                generation,
                output={"error": str(error)},
                metadata={"prompt_version": prompt_version,
                          "latency_ms": round((time.perf_counter() - started) * 1000, 1)},
                level="ERROR",
                status_message=str(error)[:500],
            )
        raise error from exc
    except Exception as exc:
        if tracer and generation:
            tracer.update_generation(
                generation,
                output={"error": str(exc)},
                metadata={"prompt_version": prompt_version,
                          "latency_ms": round((time.perf_counter() - started) * 1000, 1)},
                level="ERROR",
                status_message=str(exc)[:500],
            )
        raise
    if tracer and generation:
        usage: Dict[str, Any] = result.usage()
        usage["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        tracer.update_generation(
            generation,
            output=result.text,
            usage_metadata=usage,
            metadata={"prompt_version": prompt_version},
        )
    return result.text


def get_latest_query(messages: List) -> str:
    """The most recent human message, or an empty string."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg.content
    return ""


def parse_json_object(text: str) -> Dict[str, Any]:
    """The first JSON object in the text, tolerating code fences and prose."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"no JSON object in LLM output: {text[:100]!r}")
    return json.loads(text[start : end + 1])


def parse_question_lines(text: str, limit: int) -> List[str]:
    """Clean numbered/bulleted LLM lines into unique questions, capped at limit."""
    questions: List[str] = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:\d+[.)]\s*|[-*]\s*)", "", line).strip()
        if line and line not in questions:
            questions.append(line)
    return questions[:limit]


def context_and_sources(hits: List[Dict[str, Any]]) -> Tuple[str, List[SourceItem]]:
    """Number excerpts by unique stored URL and build the matching source list."""
    numbers: Dict[str, int] = {}
    sources: Dict[str, SourceItem] = {}
    parts = []
    for hit in hits:
        url = hit.get("content_url") or ""
        if not url:
            continue  # never cite what was not stored
        if url not in numbers:
            numbers[url] = len(numbers) + 1
            sources[url] = SourceItem(
                title=hit.get("title") or "",
                url=url,
                source_domain=hit.get("source_domain") or "",
            )
        number = numbers[url]
        sources[url].relevance_score = max(
            sources[url].relevance_score, float(hit.get("rerank_score") or 0.0)
        )
        parts.append(
            f"[{number}] Source: {url}\n"
            f"Company: {hit.get('source_domain') or 'unknown'}\n"
            f"Title: {hit.get('title') or 'Untitled'}\n"
            f"Content: {hit.get('chunk_text') or ''}"
        )
    return "\n\n".join(parts), list(sources.values())
