"""Validate context values before deriving persistent cache partitions."""

import pytest

from semantic_cache import CacheContext


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_context_rejects_nonfinite_temperature(value):
    with pytest.raises(ValueError, match="finite"):
        CacheContext("tenant", "model", "v1", temperature=value).namespace()


@pytest.mark.parametrize("value", [True, False, "0.5"])
def test_context_rejects_nonnumeric_temperature(value):
    with pytest.raises(TypeError, match="temperature"):
        CacheContext("tenant", "model", "v1", temperature=value).namespace()


def test_different_valid_temperatures_remain_partitioned():
    assert (CacheContext("t", "m", "v", temperature=0.0).namespace()
            != CacheContext("t", "m", "v", temperature=0.5).namespace())


def test_longest_context_namespace_is_accepted_by_cache():
    from semantic_cache import SemanticCache

    namespace = CacheContext("t", "m", "v", prefix="p" * 223).namespace()
    assert len(namespace) == 256
    with SemanticCache(namespace=namespace) as cache:
        cache.set("What is Python?", "A programming language")
        assert cache.get("What is Python?").response == "A programming language"


def test_context_rejects_prefix_that_cannot_fit_store_namespace():
    with pytest.raises(ValueError, match="223"):
        CacheContext("t", "m", "v", prefix="p" * 224).namespace()
