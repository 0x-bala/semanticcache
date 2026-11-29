"""Offline synthetic exact-search benchmark with a full-sort reference.

Run: python benchmarks/vector_search.py --sizes 1000 10000 100000
Results measure vector retrieval only, not embeddings, SQLite or hit guards.
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np

from semantic_cache.store import VectorIndex


def full_sort(index: VectorIndex, query: np.ndarray, top_k: int) -> tuple[list, list]:
    """Reproduce the original exact-search algorithm for comparison."""
    scores = index.active_matrix() @ query
    eligible = np.flatnonzero(scores >= -1.0)
    order = eligible[np.argsort(scores[eligible])[::-1][:top_k]]
    return [index.ids[int(i)] for i in order], [float(scores[int(i)]) for i in order]


def main() -> None:
    """Print timings and exact reference agreement for seeded random vectors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1000, 10000, 100000])
    parser.add_argument("--dimensions", type=int, default=128)
    parser.add_argument("--queries", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if min(*args.sizes, args.dimensions, args.queries, args.top_k) < 1:
        parser.error("sizes, dimensions, queries and top-k must all be positive")
    rng = np.random.default_rng(42)
    results = []
    for size in args.sizes:
        matrix = rng.standard_normal((size, args.dimensions)).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        queries = rng.standard_normal((args.queries, args.dimensions)).astype(np.float32)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
        index = VectorIndex(list(range(size)), matrix, args.dimensions, ann_backend=None)
        timings: dict[str, list[float]] = {"full_sort": [], "optimized": []}
        matches = 0
        for query in queries[:5]:
            full_sort(index, query, args.top_k)
            index.search(query, args.top_k)
        for number, query in enumerate(queries):
            outputs = {}
            methods = [
                ("full_sort", lambda: full_sort(index, query, args.top_k)),
                ("optimized", lambda: index.search(query, args.top_k)),
            ]
            for name, method in methods[::1 if number % 2 else -1]:
                start = time.perf_counter_ns()
                outputs[name] = method()
                timings[name].append((time.perf_counter_ns() - start) / 1000)
            matches += outputs["full_sort"] == outputs["optimized"]
        baseline = float(np.median(timings["full_sort"]))
        optimized = float(np.median(timings["optimized"]))
        results.append({
            "entries": size,
            "full_sort_p50_us": baseline,
            "optimized_p50_us": optimized,
            "speedup": baseline / optimized,
            "exact_reference_matches": matches,
            "queries": args.queries,
        })
        if matches != args.queries:
            raise AssertionError(f"Retrieval disagreed with full sort for size {size}")
    print(json.dumps({
        "synthetic": True,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "dimensions": args.dimensions,
        "top_k": args.top_k,
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
