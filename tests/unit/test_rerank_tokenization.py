"""The reranker must keep its assistant suffix when a document is truncated.

Qwen3-Reranker scores ``yes`` vs ``no`` at the final assistant position. Truncating
``prefix + document + suffix`` from the right dropped the suffix on long chunks and
produced arbitrary scores (live R009 scored 0.892 on an unrelated 4,584-char chunk).
"""

import importlib.util
from pathlib import Path


def load_models_service():
    spec = importlib.util.spec_from_file_location("models_service", Path("modal_app/models_service.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False, truncation=False, max_length=None):
        tokens = list(text)
        if truncation and max_length is not None:
            tokens = tokens[:max_length]
        return tokens


def test_long_document_is_truncated_before_the_preserved_suffix():
    module = load_models_service()
    ids = module._build_rerank_inputs(
        FakeTokenizer(), "PREFIX", "D" * 30, "SUFFIX", max_length=20
    )

    assert ids == list("PREFIX") + list("D" * 8) + list("SUFFIX")
    assert len(ids) == 20


def test_oversized_prefix_cannot_push_the_suffix_past_max_length():
    module = load_models_service()
    ids = module._build_rerank_inputs(
        FakeTokenizer(), "P" * 30, "D" * 30, "SUFFIX", max_length=10
    )

    assert ids == list("P" * 4) + list("SUFFIX")
    assert len(ids) == 10
