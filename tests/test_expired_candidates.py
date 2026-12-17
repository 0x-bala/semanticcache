"""Expired nearest vectors must not starve live candidates in loaded indexes."""

import numpy as np
import pytest

from semantic_cache import SQLiteStore


@pytest.mark.parametrize("embedder", [None, "model"])
def test_expired_candidates_are_refilled_without_explicit_maintenance(monkeypatch, embedder):
    clock = [1000.0]
    monkeypatch.setattr("semantic_cache.store.time.time", lambda: clock[0])
    query = np.array([1, 0, 0, 0], dtype=np.float32)
    live = np.array([0.8, 0.6, 0, 0], dtype=np.float32)
    with SQLiteStore(embedding_dim=4, batch_writes=False) as store:
        for i in range(6):
            store.add("n", f"expired-{i}", query, "stale", 1, embedder=embedder or "")
        store.add("n", "live", live, "valid", None, embedder=embedder or "")
        clock[0] += 2
        candidates = store.search_candidates("n", query, embedder, top_k=1)
        assert [entry.response for entry in candidates] == ["valid"]
        assert store.search_candidates("n", query, embedder, top_k=1,
                                       min_similarity=0.9) == []
        assert store.invalidate_expired() == 6
        assert store.search("n", query, embedder).response == "valid"
