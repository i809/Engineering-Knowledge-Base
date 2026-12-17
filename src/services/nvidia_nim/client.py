"""NVIDIA NIM LLM client (OpenAI-compatible API)."""

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx
from pydantic import BaseModel, Field
from src.exceptions import LLMEmptyResponseError

logger = logging.getLogger(__name__)

HEALTH_CACHE_SECONDS = 300.0


@dataclass(frozen=True)
class LLMResult:
    """A generated answer plus the usage Langfuse needs for one generation."""

    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def usage(self) -> Dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


class NVIDIANIMMessage(BaseModel):
    """Message in chat format.

    ``content`` is optional because reasoning models return ``content: null``
    when the token budget is spent on reasoning tokens instead.
    """
    role: str
    content: Optional[str] = None


class NVIDIANIMChatRequest(BaseModel):
    """Chat completion request for NVIDIA NIM."""
    model: str
    messages: List[NVIDIANIMMessage]
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 4096
    stream: bool = False
    stop: Optional[List[str]] = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0


class NVIDIANIMChatChoice(BaseModel):
    """Single choice in chat completion response."""
    index: int
    message: NVIDIANIMMessage
    finish_reason: Optional[str] = None


class NVIDIANIMUsage(BaseModel):
    """Token usage information."""
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class NVIDIANIMChatResponse(BaseModel):
    """Chat completion response from NVIDIA NIM."""
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[NVIDIANIMChatChoice]
    usage: NVIDIANIMUsage
    system_fingerprint: Optional[str] = None


class NVIDIANIMStreamChoice(BaseModel):
    """Streaming choice delta."""
    index: int
    delta: Dict[str, Any]
    finish_reason: Optional[str] = None


class NVIDIANIMStreamResponse(BaseModel):
    """Streaming response chunk."""
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: List[NVIDIANIMStreamChoice]
    system_fingerprint: Optional[str] = None


class NVIDIANIMModelsResponse(BaseModel):
    """Models list response."""
    object: str = "list"
    data: List[Dict[str, Any]]


from src.observability.metrics import (
    NIM_EMPTY_RESPONSES_TOTAL,
    NIM_GENERATION_DURATION_SECONDS,
    NIM_GENERATION_REQUESTS_TOTAL,
    NIM_GENERATION_RETRIES_TOTAL,
)


def _finish_reason_label(finish_reason: Optional[str]) -> str:
    if finish_reason in {"stop", "length", "content_filter", "tool_calls"}:
        return finish_reason
    return "none" if finish_reason is None else "other"


class NVIDIANIMClient:
    """NVIDIA NIM LLM client with OpenAI-compatible interface.

    Supports both streaming and non-streaming chat completions.
    Uses the NVIDIA NIM API endpoint (integrate.api.nvidia.com/v1 or self-hosted).
    """

    def __init__(
        self,
        base_url: str = "https://integrate.api.nvidia.com/v1",
        api_key: str = "",
        model: str = "meta/llama-3.1-70b-instruct",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 4096,
        timeout_seconds: int = 120,
        stream: bool = True,
        health_check_enabled: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("NVIDIA_NIM_API_KEY", "")
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.stream = stream
        self.health_check_enabled = health_check_enabled

        self._http_client: Optional[httpx.AsyncClient] = None
        self._models_cache: Optional[List[Dict]] = None
        self._healthy_until = 0.0

    async def _get_http_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client with auth headers."""
        if self._http_client is None:
            headers = {
                "Content-Type": "application/json",
            }
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            self._http_client = httpx.AsyncClient(
                base_url=self.base_url,
                headers=headers,
                timeout=httpx.Timeout(self.timeout_seconds),
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        return self._http_client

    def _build_request(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: Optional[bool] = None,
        stop: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Build chat completion request payload."""
        return {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "top_p": top_p if top_p is not None else self.top_p,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
            "stream": stream if stream is not None else self.stream,
            "stop": stop,
        }

    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: Optional[bool] = None,
        stop: Optional[List[str]] = None,
    ) -> NVIDIANIMChatResponse:
        """Non-streaming chat completion."""
        client = await self._get_http_client()
        payload = self._build_request(
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stream=False,
            stop=stop,
        )

        response = await client.post("/chat/completions", json=payload)

        if response.status_code != 200:
            error_text = response.text
            logger.error(f"NVIDIA NIM error: {response.status_code} - {error_text}")
            raise RuntimeError(f"NVIDIA NIM chat completion failed: {response.status_code} - {error_text}")

        return NVIDIANIMChatResponse(**response.json())

    async def chat_completion_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
    ) -> AsyncGenerator[NVIDIANIMStreamResponse, None]:
        """Streaming chat completion - yields chunks as they arrive."""
        client = await self._get_http_client()
        payload = self._build_request(
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stream=True,
            stop=stop,
        )

        async with client.stream("POST", "/chat/completions", json=payload) as response:
            if response.status_code != 200:
                error_text = await response.aread()
                logger.error(f"NVIDIA NIM stream error: {response.status_code} - {error_text}")
                raise RuntimeError(f"NVIDIA NIM streaming failed: {response.status_code} - {error_text}")

            async for line in response.aiter_lines():
                line = line.strip()
                if not line:
                    continue

                if line.startswith("data: "):
                    data_str = line[6:]  # Remove "data: " prefix
                    if data_str == "[DONE]":
                        break
                    try:
                        import json
                        chunk_data = json.loads(data_str)
                        yield NVIDIANIMStreamResponse(**chunk_data)
                    except json.JSONDecodeError:
                        logger.warning(f"Failed to parse stream chunk: {data_str}")
                        continue
                    except Exception as e:
                        logger.warning(f"Failed to validate stream chunk: {e}")
                        continue

    async def list_models(self) -> NVIDIANIMModelsResponse:
        """List available models."""
        client = await self._get_http_client()

        # Use cache if available
        if self._models_cache is not None:
            return NVIDIANIMModelsResponse(data=self._models_cache)

        response = await client.get("/models")

        if response.status_code != 200:
            raise RuntimeError(f"NVIDIA NIM models list failed: {response.status_code}")

        data = response.json()
        self._models_cache = data.get("data", [])
        return NVIDIANIMModelsResponse(**data)

    async def health_check(self) -> bool:
        """Healthy only if our key is accepted.

        The hosted model listing answers without credentials, so GET /models proves nothing
        about the key. A one-token completion does; the answer is cached for a few minutes so
        health polling does not spend requests, and failures are never cached.
        """
        if not self.health_check_enabled:
            return True
        if not self.api_key:
            logger.warning("NVIDIA NIM health check: no API key configured")
            return False
        now = time.monotonic()
        if self._healthy_until > now:
            return True
        try:
            client = await self._get_http_client()
            response = await client.post(
                "/chat/completions",
                json={"model": self.model, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1},
                timeout=10.0,
            )
        except Exception as e:
            logger.warning(f"NVIDIA NIM health check failed: {e}")
            return False
        healthy = response.status_code == 200 or response.status_code == 429  # 429: key accepted
        if healthy:
            self._healthy_until = now + HEALTH_CACHE_SECONDS
        else:
            logger.warning(f"NVIDIA NIM health check: HTTP {response.status_code}")
        return healthy

    async def close(self):
        """Close HTTP client."""
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None

    # Convenience methods for common use cases

    async def generate_with_usage(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResult:
        """Like :meth:`generate`, but also returns the tokens the call used.

        A reasoning model can return ``content: null`` when its token budget is
        spent on ``reasoning_content``. That is reported as
        :class:`LLMEmptyResponseError` so callers degrade deliberately instead
        of failing inside response validation.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        started = time.perf_counter()
        outcome = "error"
        try:
            budget = max_tokens if max_tokens is not None else self.max_tokens
            attempts = 2  # one bounded retry for transient empty responses
            finish_reason = None
            for attempt in range(1, attempts + 1):
                response = await self.chat_completion(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                choice = response.choices[0]
                content = choice.message.content
                finish_reason = choice.finish_reason
                if content and content.strip():
                    outcome = "ok"
                    usage = getattr(response, "usage", None)
                    return LLMResult(
                        text=content,
                        model=getattr(response, "model", None) or self.model,
                        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                        total_tokens=getattr(usage, "total_tokens", 0) or 0,
                    )
                NIM_EMPTY_RESPONSES_TOTAL.labels(
                    finish_reason=_finish_reason_label(finish_reason)
                ).inc()
                if finish_reason == "length" or attempt == attempts:
                    break
                NIM_GENERATION_RETRIES_TOTAL.inc()
                logger.warning(
                    "NVIDIA NIM returned empty content (finish_reason=%r); retrying once (%d/%d)",
                    finish_reason,
                    attempt + 1,
                    attempts,
                )

            outcome = "empty"
            raise LLMEmptyResponseError(
                "NVIDIA NIM returned no message content "
                f"(finish_reason={finish_reason!r}, max_tokens={budget}); "
                "raise max_tokens or use a non-reasoning model"
            )
        finally:
            NIM_GENERATION_REQUESTS_TOTAL.labels(outcome=outcome).inc()
            NIM_GENERATION_DURATION_SECONDS.observe(time.perf_counter() - started)

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Simple text generation (non-streaming); see :meth:`generate_with_usage`."""
        result = await self.generate_with_usage(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return result.text

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> AsyncGenerator[str, None]:
        """Simple text generation (streaming)."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        async for chunk in self.chat_completion_stream(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            if chunk.choices and chunk.choices[0].delta.get("content"):
                yield chunk.choices[0].delta["content"]