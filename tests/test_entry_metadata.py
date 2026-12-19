"""Read snapshots preserve TTL, partition and usage metadata without aliasing."""

import numpy as np
import pytest

from semantic_cache import SQLiteStore


@pytest.mark.parametrize("exact", [True, False])
def test_store_reads_return_complete_independent_entry_snapshots(exact):
    vector = np.array([1, 0, 0, 0], dtype=np.float32)
    with SQLiteStore(embedding_dim=4, batch_writes=False) as store:
        entry_id = store.add("tenant", "question", vector, "answer", 60, embedder="model")
        store.record_hit(entry_id)

        def read():
            if exact:
                return store.find_exact("tenant", store._exact_hash("question"), "model")
            return store.search("tenant", vector, "model")

        entry = read()
        assert entry.id == entry_id
        assert entry.namespace == "tenant"
        assert entry.embedder == "model"
        assert entry.query_hash == store._exact_hash("question")
        assert entry.hits == 1
        assert entry.last_hit_at >= entry.created_at > 0
        assert entry.expires_at > entry.created_at
        entry.response = "changed outside store"
        assert read().response == "answer"
