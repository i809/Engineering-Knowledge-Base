"""Exact-match query-embedding cache: keys, TTL, failures and batch misses."""

import json
from datetime import timedelta

import pytest
from src.config import Settings
from src.services.cache.query_embeddings import QueryEmbeddingCache
from src.services.embeddings.sentence_transformers.factory import EmbeddingsClientWrapper
from src.services.modal_models.client import ModalUnavailableError


class FakeRedis:
    def __init__(self):
        self.store = {}
        self.ttls = []
        self.fail_get = False
        self.fail_set = False

    def get(self, key):
        if self.fail_get:
            raise ConnectionError("redis down")
        return self.store.get(key)

    def set(self, key, value, ex=None):
        if self.fail_set:
            raise ConnectionError("redis down")
        self.store[key] = value
        self.ttls.append(ex)
        return True


class FakeModels:
    def __init__(self, fail_times=0):
        self.calls = []
        self.fail_times = fail_times

    def embed(self, texts, is_query=False):
        self.calls.append((list(texts), is_query))
        if self.fail_times:
            self.fail_times -= 1
            raise ModalUnavailableError("cold start timeout")
        return [[float(len(text)), 0.0] for text in texts]


def make_wrapper(redis_client, models, prompt_version="embed-query-v1", dimension=2):
    cache = QueryEmbeddingCache(redis_client, "model-a", prompt_version, ttl_hours=6)
    return EmbeddingsClientWrapper(models, "model-a", dimension, query_cache=cache)


def test_exact_hit_avoids_modal_and_sets_the_configured_ttl():
    from src.observability.metrics import REGISTRY

    hit_before = (
        REGISTRY.get_sample_value(
            "rag_cache_requests_total",
            {"cache": "query_embedding", "result": "hit"},
        )
        or 0.0
    )
    redis_client = FakeRedis()
    models = FakeModels()
    wrapper = make_wrapper(redis_client, models)

    assert wrapper.embed_query("hello") == [5.0, 0.0]
    assert wrapper.embed_query("hello") == [5.0, 0.0]
    assert models.calls == [(["hello"], True)]
    assert redis_client.ttls == [timedelta(hours=6)]
    assert (
        REGISTRY.get_sample_value(
            "rag_cache_requests_total",
            {"cache": "query_embedding", "result": "hit"},
        )
        or 0.0
    ) == hit_before + 1


def test_cache_key_depends_on_query_model_and_prompt_version():
    redis_client = FakeRedis()
    base = QueryEmbeddingCache(redis_client, "model-a", "embed-query-v1", 6)
    other_model = QueryEmbeddingCache(redis_client, "model-b", "embed-query-v1", 6)
    other_prompt = QueryEmbeddingCache(redis_client, "model-a", "embed-query-v2", 6)

    keys = {base._key("hello"), base._key("other"), other_model._key("hello"),
            other_prompt._key("hello")}

    assert len(keys) == 4
    assert base._key("hello") == QueryEmbeddingCache(
        redis_client, "model-a", "embed-query-v1", 6
    )._key("hello")


def test_embedding_failure_is_never_cached():
    redis_client = FakeRedis()
    models = FakeModels(fail_times=1)
    wrapper = make_wrapper(redis_client, models)

    with pytest.raises(ModalUnavailableError):
        wrapper.embed_query("hello")

    assert redis_client.store == {}

    assert wrapper.embed_query("hello") == [5.0, 0.0]
    assert len(redis_client.store) == 1


def test_redis_errors_are_cache_misses_and_writes_are_ignored():
    redis_client = FakeRedis()
    redis_client.fail_get = True
    redis_client.fail_set = True
    models = FakeModels()
    wrapper = make_wrapper(redis_client, models)

    assert wrapper.embed_query("hello") == [5.0, 0.0]
    assert wrapper.embed_query("hello") == [5.0, 0.0]
    assert len(models.calls) == 2


@pytest.mark.parametrize("raw", ["not json", '{"not": "a list"}', '"text"'])
def test_malformed_cache_entry_is_a_miss_and_is_replaced(raw):
    redis_client = FakeRedis()
    cache = QueryEmbeddingCache(redis_client, "model-a", "embed-query-v1", 6)
    redis_client.store[cache._key("q")] = raw
    models = FakeModels()
    wrapper = EmbeddingsClientWrapper(
        models, "model-a", 2, query_cache=cache
    )

    assert wrapper.embed_query("q") == [1.0, 0.0]
    assert models.calls == [(["q"], True)]
    assert json.loads(redis_client.store[cache._key("q")]) == [1.0, 0.0]


def test_cached_vector_with_the_wrong_dimension_is_a_miss():
    redis_client = FakeRedis()
    cache = QueryEmbeddingCache(redis_client, "model-a", "embed-query-v1", 6)
    redis_client.store[cache._key("q")] = json.dumps([1.0, 2.0, 3.0])
    models = FakeModels()
    wrapper = EmbeddingsClientWrapper(models, "model-a", 2, query_cache=cache)

    assert wrapper.embed_query("q") == [1.0, 0.0]
    assert models.calls == [(["q"], True)]


def test_embed_queries_only_embeds_misses_in_one_call_and_keeps_order():
    redis_client = FakeRedis()
    models = FakeModels()
    wrapper = make_wrapper(redis_client, models)

    assert wrapper.embed_query("bb") == [2.0, 0.0]
    models.calls.clear()

    assert wrapper.embed_queries(["a", "bb", "ccc"]) == [
        [1.0, 0.0],
        [2.0, 0.0],
        [3.0, 0.0],
    ]
    assert models.calls == [(["a", "ccc"], True)]

    models.calls.clear()
    assert wrapper.embed_queries(["a", "bb", "ccc"]) == [
        [1.0, 0.0],
        [2.0, 0.0],
        [3.0, 0.0],
    ]
    assert models.calls == []


def test_cache_factory_disables_cache_when_redis_is_unavailable(monkeypatch):
    import src.services.cache.factory as cache_factory

    def fail(_settings):
        raise ConnectionError("redis down")

    monkeypatch.setattr(cache_factory, "make_redis_client", fail)

    assert cache_factory.make_query_embedding_cache(Settings()) is None


def test_search_service_still_builds_when_embedding_cache_is_unavailable(monkeypatch):
    import src.services.cache.factory as cache_factory
    from src.services.search.factory import make_search_service

    def fail(_settings):
        raise ConnectionError("redis down")

    monkeypatch.setattr(cache_factory, "make_redis_client", fail)

    service = make_search_service(Settings(), object(), object())

    assert service._embeddings._query_cache is None
