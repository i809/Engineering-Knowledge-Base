"""Simple, efficient Langfuse tracing utility for RAG pipeline."""

import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from .client import LangfuseTracer


class RAGTracer:
    """Clean, purpose-built tracer for RAG operations."""

    def __init__(self, tracer: LangfuseTracer):
        self.tracer = tracer

    @contextmanager
    def trace_request(self, user_id: str, query: str):
        """Main request trace context manager."""
        trace = None
        try:
            with self.tracer.trace_rag_request(
                query=query, user_id=user_id, session_id=f"session_{user_id}", metadata={"simplified_tracing": True}
            ) as trace:
                yield trace
        finally:
            if trace:
                self.tracer.flush()

    @contextmanager
    def trace_embedding(self, trace, query: str):
        """Query embedding operation with timing."""
        start_time = time.time()
        span = self.tracer.create_span(
            trace=trace, name="query_embedding", input_data={"query": query, "query_length": len(query)}
        )
        try:
            yield span
        finally:
            duration = time.time() - start_time
            if span:
                self.tracer.update_span(span=span, output={"embedding_duration_ms": round(duration * 1000, 2), "success": True})
                span.end()

    @contextmanager
    def trace_search(self, trace, query: str, top_k: int):
        """Search operation with timing."""
        span = self.tracer.create_span(trace=trace, name="search_retrieval", input_data={"query": query, "top_k": top_k})
        try:
            yield span
        finally:
            if span:
                span.end()

    def end_search(
        self,
        span,
        chunks: List[Dict],
        sources: List[str],
        total_hits: int,
        *,
        latency_ms: Optional[float] = None,
        result=None,
    ):
        """End search span with results, latency and the estimated Modal cost."""
        if not span:
            return

        output = {
            "chunks_returned": len(chunks),
            "unique_sources": len(set(sources)),
            "total_hits": total_hits,
            "sources": list(dict.fromkeys(sources)),
        }
        metadata: Dict[str, Any] = {}
        if latency_ms is not None:
            metadata["latency_ms"] = round(latency_ms, 1)
        if result is not None:
            output["degraded"] = bool(getattr(result, "degraded", False))
            output["confidence"] = getattr(result, "confidence", "unknown")
            metadata["modal_seconds"] = float(getattr(result, "modal_seconds", 0.0))
            metadata["modal_cost_usd"] = float(getattr(result, "modal_cost_usd", 0.0))

        self.tracer.update_span(span=span, output=output, metadata=metadata or None)

    @contextmanager
    def trace_prompt_construction(self, trace, chunks: List[Dict]):
        """Prompt building with timing."""
        span = self.tracer.create_span(trace=trace, name="prompt_construction", input_data={"chunk_count": len(chunks)})
        try:
            yield span
        finally:
            if span:
                span.end()

    def end_prompt(self, span, prompt: str):
        """End prompt span with final prompt."""
        if not span:
            return

        self.tracer.update_span(
            span=span,
            output={
                "prompt_length": len(prompt),
                # Don't duplicate the full prompt here since it's in llm_generation input
                "prompt_preview": prompt[:200] + "..." if len(prompt) > 200 else prompt,
            },
        )

    @contextmanager
    def trace_generation(self, trace, model: str, prompt: str, prompt_version: Optional[str] = None):
        """LLM generation with timing, model and prompt version."""
        generation = self.tracer.create_generation(
            trace,
            name="llm_generation",
            model=model,
            input_data={"model": model, "prompt_length": len(prompt), "prompt": prompt},
            prompt_version=prompt_version,
        )
        try:
            yield generation
        finally:
            if generation:
                generation.end()

    def end_generation(
        self,
        span,
        response: str,
        model: str,
        usage: Optional[Dict[str, Any]] = None,
        prompt_version: Optional[str] = None,
    ):
        """End generation span with response, token usage and prompt version."""
        if not span:
            return

        metadata = {"model_used": model}
        if prompt_version:
            metadata["prompt_version"] = prompt_version
        if usage and "latency_ms" in usage:
            metadata["latency_ms"] = usage["latency_ms"]
        self.tracer.update_generation(
            span,
            output={"response": response, "response_length": len(response), "model_used": model},
            usage_metadata=usage,
            metadata=metadata,
        )

    def end_request(self, trace, response: str, total_duration: float):
        """End main request trace."""
        if not trace:
            return

        try:
            trace.update(
                output={"answer": response, "total_duration_seconds": round(total_duration, 3), "response_length": len(response)}
            )
        except Exception:
            # Silently fail - don't break the request for tracing issues
            pass
