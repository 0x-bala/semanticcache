"""Offline regression tests on the labeled pair set (tests/live/pairs.json).

These need no network and no embedding model, so they run in CI on every push. They protect the
property that matters most for a cache: it must never serve a cached answer to a different question.
The real-embedding check (Ollama + cross-encoder) is benchmarks/eval_pairs.py.
"""

from __future__ import annotations

import json
import os

import pytest

from semantic_cache import HashingEmbedder, SemanticCache, SQLiteStore
from semantic_cache.guard import GuardVerdict, check_match, is_time_sensitive_query

PAIRS_PATH = os.path.join(os.path.dirname(__file__), "live", "pairs.json")
with open(PAIRS_PATH, encoding="utf-8") as _f:
    PAIRS = json.load(_f)["pairs"]

DIFFERENT = [p for p in PAIRS if p["label"] == "different"]
GUARD_CHECKED = [p for p in DIFFERENT if p["category"] != "time_sensitive"]
TIME_SENSITIVE = [p for p in DIFFERENT if p["category"] == "time_sensitive"]


def _ids(pairs):
    return [p["id"] for p in pairs]


def test_pairs_file_is_well_formed() -> None:
    ids = [p["id"] for p in PAIRS]
    assert len(ids) == len(set(ids)), "duplicate pair ids"
    assert {p["label"] for p in PAIRS} == {"same", "different"}
    for p in PAIRS:
        assert p["cached"].strip() and p["query"].strip(), p["id"]
        if p["category"] != "time_sensitive":
            assert p["cached"] != p["query"], f"{p['id']}: identical pair outside time_sensitive"
    assert sum(p["label"] == "same" for p in PAIRS) >= 30
    assert len(DIFFERENT) >= 50


@pytest.mark.parametrize("pair", GUARD_CHECKED, ids=_ids(GUARD_CHECKED))
def test_guard_never_accepts_a_different_pair(pair) -> None:
    """ACCEPT means 'serve without a verifier', so it must never happen for a different pair."""
    result = check_match(pair["query"], pair["cached"], allow_question_intent_mismatch=True)
    if pair.get("known_gap"):
        pytest.skip(f"{pair['id']} is a documented known gap")
    assert result.verdict != GuardVerdict.ACCEPT, (
        f"guard ACCEPTs {pair['cached']!r} -> {pair['query']!r}: {result.reason}"
    )


@pytest.mark.parametrize("pair", TIME_SENSITIVE, ids=_ids(TIME_SENSITIVE))
def test_time_sensitive_queries_are_never_cached(pair) -> None:
    assert is_time_sensitive_query(pair["query"])


@pytest.mark.parametrize("pair", DIFFERENT, ids=_ids(DIFFERENT))
def test_full_path_without_verifier_never_serves_a_different_pair(pair) -> None:
    """End to end through SemanticCache.get(): guard on, no verifier -> VERIFY must be a miss."""
    if pair.get("known_gap"):
        pytest.skip(f"{pair['id']} is a documented known gap")
    cache = SemanticCache(
        embedder=HashingEmbedder(), store=SQLiteStore(":memory:"), threshold=0.5, guard=True
    )
    try:
        cache.set(pair["cached"], "ANSWER")
        assert cache.get(pair["query"]) is None, (
            f"served {pair['cached']!r} for {pair['query']!r}"
        )
    finally:
        cache.close(close_store=True)


@pytest.mark.parametrize(
    "pair", [p for p in PAIRS if p["category"] == "formatting"], ids=lambda p: p["id"]
)
def test_formatting_variants_hit(pair) -> None:
    """Case, punctuation and trailing '?' differences are served by the exact-match tier."""
    cache = SemanticCache(
        embedder=HashingEmbedder(), store=SQLiteStore(":memory:"), threshold=0.85, guard=True
    )
    try:
        cache.set(pair["cached"], "ANSWER")
        result = cache.get(pair["query"])
        assert result is not None and result.response == "ANSWER"
    finally:
        cache.close(close_store=True)
