"""The Ragas judge wires the server LLM and the shared Modal embeddings, without calling them."""

import asyncio
from types import SimpleNamespace

from src.services.evaluation.judge import ModalEmbeddingsForRagas, RagasJudge, make_judge


class FakeEmbeddings:
    def embed_query(self, text):
        return [1.0, 0.0]

    def embed_passages(self, texts):
        return [[1.0, 0.0] for _ in texts]


def test_modal_adapter_exposes_ragas_embedding_methods():
    adapter = ModalEmbeddingsForRagas(FakeEmbeddings())

    assert adapter.embed_text("question") == [1.0, 0.0]
    assert asyncio.run(adapter.aembed_text("question")) == [1.0, 0.0]
    assert adapter.embed_texts(["a", "b"]) == [[1.0, 0.0], [1.0, 0.0]]
    assert asyncio.run(adapter.aembed_texts(["a"])) == [[1.0, 0.0]]


def test_judge_uses_the_configured_server_llm():
    judge = RagasJudge(
        base_url="http://127.0.0.1:9/v1",
        api_key="test-key",
        model="test-model",
        embeddings=FakeEmbeddings(),
    )

    assert judge._faithfulness is not None
    assert judge._relevancy is not None


def test_make_judge_reads_nim_settings():
    settings = SimpleNamespace(
        nvidia_nim=SimpleNamespace(
            base_url="http://127.0.0.1:9/v1",
            api_key="test-key",
            model="test-model",
            timeout_seconds=30,
        )
    )

    judge = make_judge(settings, FakeEmbeddings())

    assert judge._faithfulness is not None
