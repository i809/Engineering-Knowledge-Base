import logging
import re
from contextlib import contextmanager
from typing import Any, Dict, Optional

from langfuse import Langfuse, propagate_attributes
from src.config import Settings

logger = logging.getLogger(__name__)

REDACTED = "[redacted]"
_SECRET_KEY = re.compile(
    r"(api[_-]?key|secret|token|password|passwd|authorization|credential)", re.IGNORECASE
)
_SECRET_VALUE = re.compile(
    r"(sk-[A-Za-z0-9._-]{8,}|nvapi-[A-Za-z0-9._-]{8,}|Bearer\s+[A-Za-z0-9._-]{8,})"
)
_MAX_DEPTH = 8


def scrub(value: Any, depth: int = 0) -> Any:
    """Recursively remove credentials before anything reaches Langfuse.

    Keys that name a secret are replaced whole; secret-looking values (bearer
    strings, provider prefixes) are replaced wherever they appear. Everything
    else is returned unchanged, so traces keep the prompt and result text.
    """
    if depth > _MAX_DEPTH:
        return "[truncated]"
    if isinstance(value, dict):
        return {
            key: REDACTED if _SECRET_KEY.search(str(key)) else scrub(item, depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [scrub(item, depth + 1) for item in value]
    if isinstance(value, str):
        return _SECRET_VALUE.sub(REDACTED, value)
    return value


class LangfuseTracer:
    """Wrapper for Langfuse v3 tracing client with CallbackHandler support."""

    def __init__(self, settings: Settings):
        self.settings = settings.langfuse
        self.client: Optional[Langfuse] = None

        if self.settings.enabled and self.settings.public_key and self.settings.secret_key:
            try:
                # Initialize Langfuse v3 singleton client
                # Configuration moved to client initialization (not handler)
                self.client = Langfuse(
                    public_key=self.settings.public_key,
                    secret_key=self.settings.secret_key,
                    host=self.settings.host,
                    flush_at=self.settings.flush_at,
                    flush_interval=self.settings.flush_interval,
                    debug=self.settings.debug,
                )
                logger.info(f"Langfuse v3 tracing initialized (host: {self.settings.host})")
            except Exception as e:
                logger.error(f"Failed to initialize Langfuse: {e}")
                self.client = None
        else:
            logger.info("Langfuse tracing disabled or missing credentials")

    def get_callback_handler(
        self,
        trace_name: Optional[str] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[list[str]] = None,
    ):
        """
        Get a CallbackHandler for LangChain/LangGraph integration.

        Langfuse v5 sets trace name, user, session and metadata through
        ``propagate_attributes`` around the instrumented call; the handler
        itself only needs the project key.

        Args:
            trace_name: Optional name for the trace
            user_id: Optional user identifier
            session_id: Optional session identifier
            metadata: Additional metadata to attach to the trace
            tags: Optional tags for the trace

        Returns:
            CallbackHandler instance if Langfuse is enabled, None otherwise
        """
        if not self.client:
            return None

        try:
            # Import the v5 CallbackHandler (same import path as v3/v4)
            from langfuse.langchain import CallbackHandler

            return CallbackHandler(public_key=self.settings.public_key)
        except Exception as e:
            logger.error(f"Error creating CallbackHandler: {e}")
            return None

    @contextmanager
    def trace_langgraph_agent(
        self,
        name: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[list[str]] = None,
    ):
        """
        Context manager to wrap LangGraph agent execution with a top-level trace span.

        This follows the Langfuse LangGraph cookbook pattern of wrapping the entire
        graph invocation in a span for better observability.

        Usage:
            with tracer.trace_langgraph_agent(name="agentic_rag", ...) as (trace_ctx, handler):
                result = graph.invoke(input, config={"callbacks": [handler]})
                trace_ctx.update(output=result)

        Args:
            name: Name for the trace span (e.g., "agentic_rag_graph")
            user_id: Optional user identifier
            session_id: Optional session identifier
            metadata: Additional metadata to attach
            tags: Optional tags for the trace

        Yields:
            Tuple of (trace_context, callback_handler) for graph execution
        """
        if not self.client:
            # Return no-op context if Langfuse is disabled
            yield (None, None)
            return

        # Create callback handler for LangChain/LangGraph integration
        # The handler will automatically create traces
        handler = self.get_callback_handler(
            trace_name=name,
            user_id=user_id,
            session_id=session_id,
            metadata=metadata,
            tags=tags,
        )

        # In Langfuse v3, the CallbackHandler manages tracing automatically
        # We just need to return the handler and a placeholder trace context
        # The actual trace will be created by the handler
        yield (None, handler)

    def get_trace_id(self, trace=None) -> Optional[str]:
        """
        Get the current trace ID from Langfuse context.

        In Langfuse v3, the CallbackHandler manages traces automatically.
        We can get the current trace ID using get_current_trace_id().

        Args:
            trace: Deprecated, not used in v3

        Returns:
            Trace ID string or None if trace is disabled
        """
        if not self.client:
            return None

        try:
            # In Langfuse v3, use get_current_trace_id()
            trace_id = self.client.get_current_trace_id()
            return trace_id
        except Exception as e:
            logger.error(f"Error getting trace ID: {e}")
            return None

    def submit_feedback(
        self,
        trace_id: str,
        score: float,
        name: str = "user-feedback",
        comment: Optional[str] = None,
    ) -> bool:
        """
        Submit user feedback for a trace (following Langfuse cookbook pattern).

        Args:
            trace_id: Trace ID from get_trace_id()
            score: Feedback score (0-1 or -1 to 1)
            name: Name of the score (default: "user-feedback")
            comment: Optional feedback comment

        Returns:
            True if feedback was submitted successfully, False otherwise
        """
        if not self.client:
            logger.warning("Cannot submit feedback: Langfuse is disabled")
            return False

        try:
            self.client.create_score(
                trace_id=trace_id,
                name=name,
                value=score,
                comment=scrub(comment),
            )
            logger.info(f"Submitted feedback for trace {trace_id}: score={score}")
            return True
        except Exception as e:
            logger.error(f"Error submitting feedback: {e}")
            return False

    def flush(self):
        """Flush any pending traces."""
        if self.client:
            try:
                self.client.flush()
            except Exception as e:
                logger.error(f"Error flushing Langfuse: {e}")

    def shutdown(self):
        """Shutdown the Langfuse client."""
        if self.client:
            try:
                self.client.flush()
                self.client.shutdown()
            except Exception as e:
                logger.error(f"Error shutting down Langfuse: {e}")

    @contextmanager
    def trace_rag_request(
        self,
        query: str,
        user_id: str,
        session_id: str,
        metadata: Optional[Dict[str, Any]] = None,
        name: str = "rag_request",
    ):
        """Root span for one RAG request (Langfuse v5). Yields None when tracing is off.

        Tracing problems must never break a request, so setup errors yield None.
        """
        if not self.client:
            yield None
            return

        span_cm = attributes_cm = None
        try:
            span_cm = self.client.start_as_current_observation(
                name=name, as_type="span", input=scrub({"query": query}), metadata=scrub(metadata or {})
            )
            span = span_cm.__enter__()
            attributes_cm = propagate_attributes(user_id=user_id, session_id=session_id)
            attributes_cm.__enter__()
        except Exception as e:
            logger.error(f"Error starting RAG request trace: {e}")
            yield None
            return

        try:
            yield span
        finally:
            for cm in (attributes_cm, span_cm):
                try:
                    cm.__exit__(None, None, None)
                except Exception as e:
                    logger.debug(f"Error closing RAG request trace: {e}")

    def create_span(self, trace: Any, name: str, input_data: Optional[Any] = None,
                    metadata: Optional[Dict[str, Any]] = None):
        """Child span under `trace`. Caller ends it with span.end(). None if tracing is off."""
        if not self.client or trace is None:
            return None
        try:
            return trace.start_observation(
                name=name, as_type="span", input=scrub(input_data), metadata=scrub(metadata or {})
            )
        except Exception as e:
            logger.debug(f"Error creating span {name}: {e}")
            return None

    def create_generation(
        self,
        trace: Any,
        name: str,
        model: str,
        input_data: Optional[Any] = None,
        prompt_version: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """Child generation under `trace`, for one LLM call. None if tracing is off."""
        if not self.client or trace is None:
            return None
        try:
            return trace.start_observation(
                name=name,
                as_type="generation",
                model=model,
                input=scrub(input_data),
                version=prompt_version,
                metadata=scrub(metadata or {}),
            )
        except Exception as e:
            logger.debug(f"Error creating generation {name}: {e}")
            return None

    @contextmanager
    def start_generation(
        self,
        name: str,
        model: str,
        input_data: Any,
        metadata: Optional[Dict[str, Any]] = None,
        prompt_version: Optional[str] = None,
    ):
        """
        Start a generation span for LLM calls (following Langfuse cookbook pattern).

        This creates a generation observation that tracks:
        - Model name and parameters
        - Input prompt/messages
        - Output completion
        - Token usage
        - Latency

        Usage:
            with tracer.start_generation(name="decision_llm", model="llama3.2", input_data=prompt) as gen:
                response = await llm.generate(...)
                gen.update(output=response, usage_metadata={...})

        Args:
            name: Name for this generation (e.g., "decision_llm", "grading_llm")
            model: Model identifier (e.g., "llama3.2:1b", "gpt-4o")
            input_data: Input to the LLM (prompt or messages)
            metadata: Additional metadata (temperature, max_tokens, etc.)

        Yields:
            Generation context object for updates
        """
        if not self.client:
            # No-op context when disabled
            yield None
            return

        try:
            generation = self.client.start_observation(
                name=name,
                as_type="generation",
                model=model,
                input=scrub(input_data),
                version=prompt_version,
                metadata=scrub(metadata or {}),
            )
            yield generation
        except Exception as e:
            logger.error(f"Error creating generation span: {e}")
            yield None

    @contextmanager
    def start_span(
        self,
        name: str,
        input_data: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Start a generic span for non-LLM operations (following Langfuse cookbook pattern).

        Use this for operations like:
        - Document retrieval
        - Query rewriting logic
        - Document grading logic
        - Any other processing step

        Usage:
            with tracer.start_span(name="retrieve_papers", input_data={"query": q}) as span:
                docs = retrieve(...)
                span.update(output={"docs_count": len(docs)})

        Args:
            name: Name for this span (e.g., "retrieve_papers", "grade_documents")
            input_data: Input to this operation
            metadata: Additional metadata

        Yields:
            Span context object for updates
        """
        if not self.client:
            # No-op context when disabled
            yield None
            return

        try:
            span = self.client.start_observation(
                name=name,
                as_type="span",
                input=scrub(input_data),
                metadata=scrub(metadata or {}),
            )
        except Exception as e:
            logger.error(f"Error creating span: {e}")
            span = None
        yield span

    def update_generation(
        self,
        generation,
        output: Any,
        usage_metadata: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        level: Optional[str] = None,
        status_message: Optional[str] = None,
    ):
        """
        Update a generation span with output and usage metrics.

        Args:
            generation: Generation object from start_generation()
            output: LLM output/response
            usage_metadata: Token usage and timing info
                - prompt_tokens: int
                - completion_tokens: int
                - total_tokens: int
                - latency_ms: float
            metadata: Additional metadata (model, prompt version, errors)
            level: Langfuse level (e.g. "ERROR") for a failed call
            status_message: Error or status text
        """
        if not generation:
            return

        try:
            update_data: Dict[str, Any] = {"output": scrub(output)}

            if usage_metadata:
                # Add usage metadata following Langfuse v5 format
                if "prompt_tokens" in usage_metadata:
                    update_data["usage_details"] = {
                        "input": usage_metadata.get("prompt_tokens", 0),
                        "output": usage_metadata.get("completion_tokens", 0),
                        "total": usage_metadata.get("total_tokens", 0),
                    }

            merged = dict(scrub(metadata or {}))
            if usage_metadata and "latency_ms" in usage_metadata:
                merged["latency_ms"] = usage_metadata["latency_ms"]
            if merged:
                update_data["metadata"] = merged
            if level:
                update_data["level"] = level
            if status_message:
                update_data["status_message"] = status_message

            generation.update(**update_data)
            generation.end()
        except Exception as e:
            logger.error(f"Error updating generation: {e}")

    def update_span(
        self,
        span,
        output: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
        level: Optional[str] = None,
        status_message: Optional[str] = None,
    ):
        """
        Update a span with output and metadata.

        Args:
            span: Span object from start_span()
            output: Operation output
            metadata: Additional metadata to attach
            level: Log level (e.g., "ERROR", "WARNING") for error tracking
            status_message: Status or error message
        """
        if not span:
            return

        try:
            update_data = {}
            if output is not None:
                update_data["output"] = scrub(output)
            if metadata:
                update_data["metadata"] = scrub(metadata)
            if level:
                update_data["level"] = level
            if status_message:
                update_data["status_message"] = status_message

            if update_data:
                span.update(**update_data)
            span.end()
        except Exception as e:
            logger.error(f"Error updating span: {e}")
