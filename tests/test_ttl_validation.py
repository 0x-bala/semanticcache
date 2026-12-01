"""Invalid expiry values must never become non-expiring database entries."""

import numpy as np
import pytest

from semantic_cache import SQLiteStore


@pytest.mark.parametrize("ttl", [float("nan"), float("inf"), -float("inf"), True, False])
def test_invalid_ttl_leaves_store_unchanged(ttl):
    with SQLiteStore(embedding_dim=4, batch_writes=False) as store:
        with pytest.raises(ValueError, match="ttl"):
            store.add("test", "question", np.ones(4, dtype=np.float32) / 2, "answer", ttl)
        assert store.size() == 0


def test_finite_ttl_and_unlimited_lifetime_remain_supported():
    with SQLiteStore(embedding_dim=4, batch_writes=False) as store:
        vector = np.ones(4, dtype=np.float32) / 2
        store.add("test", "finite", vector, "answer", 60)
        store.add("test", "unlimited", vector, "answer", None)
        assert store.size() == 2
