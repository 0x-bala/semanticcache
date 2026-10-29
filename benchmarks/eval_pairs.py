"""Accuracy regression check on a labeled pair set (tests/live/pairs.json).

For every pair a FRESH cache is built, the `cached` question is stored with a dummy answer,
and `query` is looked up through the real SemanticCache.get() decision path (embedding search,
guard, optional verifier). No LLM is called.

  label "same"       a hit is correct, a miss is a LOST HIT (cheap: one extra LLM call)
  label "different"  a hit is a WRONG HIT (serves a wrong or stale answer): the failure that matters

Examples
  python benchmarks/eval_pairs.py                         # offline: hashing embedder
  python benchmarks/eval_pairs.py --embedder ollama       # real embeddings (Ollama running)
  python benchmarks/eval_pairs.py --embedder ollama --verifier cross-encoder
  python benchmarks/eval_pairs.py --embedder ollama --verifier cross-encoder --json out.json -v

Exit code is 1 if there are more wrong hits than --max-wrong-hits (default 0), ignoring pairs marked
"known_gap": true, or if recall is below --min-recall.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from semantic_cache import HashingEmbedder, SemanticCache, SQLiteStore  # noqa: E402

DEFAULT_PAIRS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "tests", "live", "pairs.json"
)


def load_pairs(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["pairs"]


def build_embedder(args: argparse.Namespace):
    if args.embedder == "ollama":
        from semantic_cache import OllamaEmbedder

        return OllamaEmbedder(model_name=args.ollama_model)
    return HashingEmbedder()


def build_verifier(args: argparse.Namespace):
    if args.verifier == "cross-encoder":
        from semantic_cache.cross_encoder import CrossEncoderVerifier

        return CrossEncoderVerifier(threshold=args.verifier_threshold)
    return None


def run_pair(pair: dict, embedder, verifier, args: argparse.Namespace) -> dict:
    intent = args.intent_mismatch if args.intent_mismatch is not None else verifier is not None
    cache = SemanticCache(
        embedder=embedder,
        store=SQLiteStore(":memory:"),
        threshold=args.threshold,
        guard=not args.no_guard,
        verifier=verifier,
        allow_question_intent_mismatch=intent,
    )
    try:
        cache.set(pair["cached"], "ANSWER::" + pair["cached"])
        hit = cache.get(pair["query"]) is not None
        detail: dict = {}
        if not hit:
            try:
                ex = cache.explain(pair["query"])
                detail = {
                    "decision": ex["decision"],
                    "cosine": (ex["best_candidate"] or {}).get("score"),
                    "guard": ex["guard"],
                    "verifier_score": ex["verifier_score"],
                }
            except Exception as exc:  # diagnostics must never break the run
                detail = {"decision": f"explain failed: {exc}"}
        return {"hit": hit, **detail}
    finally:
        cache.close(close_store=True)


def fmt_detail(r: dict) -> str:
    bits = [str(r.get("decision", ""))]
    if r.get("cosine") is not None:
        bits.append(f"cos={r['cosine']:.3f}")
    if r.get("guard"):
        bits.append(f"guard={r['guard']['verdict']}: {r['guard']['reason'][:60]}")
    if r.get("verifier_score") is not None:
        bits.append(f"verifier={r['verifier_score']:.3f}")
    return " | ".join(bits)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pairs", default=DEFAULT_PAIRS)
    ap.add_argument("--embedder", choices=["hashing", "ollama"], default="hashing")
    ap.add_argument("--ollama-model", default="nomic-embed-text")
    ap.add_argument("--verifier", choices=["none", "cross-encoder"], default="none")
    ap.add_argument("--verifier-threshold", type=float, default=0.9)
    ap.add_argument("--threshold", type=float, default=0.85, help="cosine threshold")
    ap.add_argument("--no-guard", action="store_true")
    ap.add_argument("--intent-mismatch", action=argparse.BooleanOptionalAction, default=None,
                    help="allow_question_intent_mismatch (default: on when a verifier is used)")
    ap.add_argument("--max-wrong-hits", type=int, default=0)
    ap.add_argument("--min-recall", type=float, default=0.0)
    ap.add_argument("--json", help="write full per-pair results to this file")
    ap.add_argument("-v", "--verbose", action="store_true", help="also list every lost hit")
    args = ap.parse_args()

    pairs = load_pairs(args.pairs)
    embedder = build_embedder(args)
    verifier = build_verifier(args)

    results = []
    for p in pairs:
        r = run_pair(p, embedder, verifier, args)
        results.append({**p, **r})

    by_cat = collections.defaultdict(lambda: [0, 0])  # category -> [correct, total]
    wrong, known, lost = [], [], []
    for r in results:
        ok = r["hit"] == (r["label"] == "same")
        by_cat[f'{r["label"]}/{r["category"]}'][1] += 1
        by_cat[f'{r["label"]}/{r["category"]}'][0] += ok
        if r["label"] == "different" and r["hit"]:
            (known if r.get("known_gap") else wrong).append(r)
        if r["label"] == "same" and not r["hit"]:
            lost.append(r)

    n_same = sum(r["label"] == "same" for r in results)
    n_diff = len(results) - n_same
    hits_same = n_same - len(lost)
    recall = hits_same / n_same if n_same else 0.0
    wrong_all = len(wrong) + len(known)

    cfg = (f"embedder={args.embedder} verifier={args.verifier} guard={not args.no_guard} "
           f"cosine>={args.threshold}")
    print(f"\n{cfg}\n")
    print(f"{'group':36} correct/total")
    for k in sorted(by_cat):
        c, t = by_cat[k]
        print(f"{k:36} {c}/{t}{'' if c == t else '   <--'}")
    print(f"\nrecall (same pairs served):        {hits_same}/{n_same} = {recall:.1%}")
    print(f"wrong hits (different pairs served): {wrong_all}/{n_diff} = "
          f"{wrong_all / n_diff:.1%}" + (f"  ({len(known)} known gaps)" if known else ""))

    if wrong or known:
        print("\nWRONG HITS (a cached answer would be served for a different question):")
        for r in wrong + known:
            tag = " [known gap]" if r.get("known_gap") else ""
            print(f"  {r['id']} {r['category']}{tag}: {r['cached']!r} -> {r['query']!r}")
    if lost and args.verbose:
        print("\nLOST HITS (correct paraphrase not served):")
        for r in lost:
            print(f"  {r['id']} {r['category']}: {r['cached']!r} -> {r['query']!r}")
            print(f"      {fmt_detail(r)}")
    elif lost:
        print(f"\n{len(lost)} lost hits (use -v to list them)")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"config": cfg, "recall": recall, "wrong_hits": wrong_all,
                       "results": results}, f, indent=1, ensure_ascii=False)
        print(f"\nwrote {args.json}")

    failed = len(wrong) > args.max_wrong_hits or recall < args.min_recall
    print("\nRESULT:", "FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
