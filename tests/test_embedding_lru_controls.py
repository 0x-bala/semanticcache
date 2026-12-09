"""Runtime controls for the bounded embedding cache."""

import numpy as np
import pytest

from semantic_cache import EmbeddingLRUCache


def test_resize_preserves_recency_and_changes_future_capacity():
    cache = EmbeddingLRUCache(3)
    vector = np.ones(4, dtype=np.float32)
    for text in ["a", "b", "c"]:
        cache.put("model", text, vector)
    cache.get("model", "a")
    cache.resize(2)
    assert cache.get("model", "b") is None
    assert cache.get("model", "a") is not None
    cache.resize(4)
    cache.put("model", "d", vector)
    cache.put("model", "e", vector)
    assert len(cache) == 4


@pytest.mark.parametrize("capacity", [0, -1, True, 2.5, "3"])
def test_invalid_resize_leaves_cache_capacity_unchanged(capacity):
    cache = EmbeddingLRUCache(2)
    with pytest.raises(ValueError, match="capacity"):
        cache.resize(capacity)
    assert cache.capacity == 2


def test_cache_info_tracks_hits_evictions_and_optional_reset():
    cache = EmbeddingLRUCache(2)
    vector = np.ones(4, dtype=np.float32)
    assert cache.get("m", "missing") is None
    for text in ["a", "b", "c"]:
        cache.put("m", text, vector)
    returned = cache.get("m", "c")
    returned[:] = 0
    assert np.array_equal(cache.get("m", "c"), vector)
    cache.resize(1)
    assert cache.cache_info() == {
        "capacity": 1, "size": 1, "hits": 2, "misses": 1, "evictions": 2,
    }
    cache.clear(reset_stats=False)
    assert cache.cache_info()["hits"] == 2
    assert cache.cache_info()["size"] == 0
    cache.clear()
    assert cache.cache_info()["hits"] == 0
    assert cache.cache_info()["misses"] == 0
    assert cache.cache_info()["evictions"] == 0
