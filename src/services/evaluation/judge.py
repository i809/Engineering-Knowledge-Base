"""Ragas judge for faithfulness and answer relevancy only.

The code-based checks in `runner.py` stay first: this judge is for the two
qualities code cannot measure, and its scores are spot-checked by hand (see
`tests/eval/judge-spot-checks.md`). Both the judge LLM and the embedding model
are the server ones: NVIDIA NIM for generation and the shared Modal embedding
service for vectors, so the judge does not introduce a second model family.
"""

import asyncio
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from openai import AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, Faithfulness


@dataclass(frozen=True)
class JudgeScores:
    faithfulness: Optional[float]
    answer_relevancy: Optional[float]


class ModalEmbeddingsForRagas(BaseRagasEmbedding):
    """Expose the shared Modal embedding service in the shape Ragas expects."""

    def __init__(self, embeddings):
        super().__init__()
        self._embeddings = embeddings

    def embed_text(self, text: str, **kwargs: Any) -> List[float]:
        return self._embeddings.embed_query(text)

    async def aembed_text(self, text: str, **kwargs: Any) -> List[float]:
        return await asyncio.to_thread(self._embeddings.embed_query, text)

    def embed_texts(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
        return self._embeddings.embed_passages(list(texts))

    async def aembed_texts(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
        return await asyncio.to_thread(self._embeddings.embed_passages, list(texts))


class RagasJudge:
    """Faithfulness and answer relevancy from the same LLM the app answers with."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        embeddings,
        timeout: float = 180.0,
        strictness: int = 3,
    ):
        client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=1)
        llm = llm_factory(model, client=client)
        self._faithfulness = Faithfulness(llm=llm)
        self._relevancy = AnswerRelevancy(
            llm=llm,
            embeddings=ModalEmbeddingsForRagas(embeddings),
            strictness=strictness,
        )

    async def score(self, question: str, answer: str,
                    contexts: Sequence[str]) -> JudgeScores:
        faithfulness = await self._faithfulness.ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=list(contexts),
        )
        relevancy = await self._relevancy.ascore(user_input=question, response=answer)
        return JudgeScores(
            faithfulness=float(faithfulness.value),
            answer_relevancy=float(relevancy.value),
        )


def make_judge(settings, embeddings) -> RagasJudge:
    """Build the judge from the same NIM settings the agent uses."""
    nim = settings.nvidia_nim
    return RagasJudge(
        base_url=nim.base_url,
        api_key=nim.api_key,
        model=nim.model,
        embeddings=embeddings,
        timeout=float(nim.timeout_seconds),
    )
