"""Exact top-k must retain full-sort results, including tied scores."""

import numpy as np
import pytest

from semantic_cache.store import VectorIndex


@pytest.mark.parametrize("top_k", [1, 5, 50, 100, 150])
@pytest.mark.parametrize("threshold", [-1.0, 0.0, 0.75, 1.0])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("count", [100, 4096])
def test_search_matches_full_sort(top_k, threshold, tied, count):
    rng = np.random.default_rng(42)
    matrix = rng.standard_normal((count, 16)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    query = rng.standard_normal(16).astype(np.float32)
    query /= np.linalg.norm(query)
    if tied:
        matrix[::2] = query
    ids = list(range(1000, 1000 + count))
    index = VectorIndex(ids, matrix, 16, ann_backend=None)
    scores = matrix @ query
    eligible = np.flatnonzero(scores >= threshold)
    order = eligible[np.argsort(scores[eligible])[::-1][:top_k]]

    actual_ids, actual_scores = index.search(query, top_k, threshold)

    assert actual_ids == [ids[int(i)] for i in order]
    assert actual_scores == [float(scores[int(i)]) for i in order]


def test_search_after_compaction_and_append():
    matrix = np.eye(8, dtype=np.float32)
    index = VectorIndex(list(range(8)), matrix, 8, ann_backend=None)
    index.remove_ids({0, 3})
    index.append(20, matrix[0])
    ids, scores = index.search(matrix[0], top_k=1)
    assert ids == [20]
    assert scores == [1.0]
