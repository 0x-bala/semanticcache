# Measuring cache quality and performance

A higher hit rate means fewer model calls. It does not establish that cached
answers are correct. Evaluate correctness on labeled examples, and measure
retrieval latency separately from embedding and model latency.

## Calibrate on labeled prompt pairs

Prepare a UTF-8 CSV with two prompts and an explicit boolean label:

```csv
query_a,query_b,should_hit
What is Python?,What is Python?,true
Convert 10 km to miles,Convert 10 miles to km,false
```

`true` means the cached answer can safely answer the new prompt. Include difficult
negative examples such as changed numbers, units, entities and negation. Separate
your calibration and held-out evaluation data; examples from your application are
more informative than a general-purpose paraphrase dataset.

From the repository root, run:

```bash
python tools/tune_threshold.py --csv pairs.csv --json-output scores.json
```

The default hashing embedder runs offline and mainly detects lexical similarity.
It is not a substitute for evaluating the embedding model used in production.
`--embedder gemini` uses the optional Gemini integration and requires credentials
and provider access. The command without `--csv` uses a small demonstration dataset;
the JSON report identifies it as `demo`. A missing explicit CSV path is an error.

The report includes threshold-level precision, recall, F1, F0.5, wrong-hit counts,
hit rates, and the recommendation. Selection requires zero observed false positives
and the requested precision floor (`--min-precision`, default 0.99), then prefers
F0.5 and hit rate. Zero observed wrong hits is not a guarantee for unseen traffic.
No recommendation is represented as JSON `null`. Very small samples or a threshold
that serves no examples provide little evidence of safety.

CSV labels accept true/false, 1/0, yes/no, y/n and hit/miss without case sensitivity.
UTF-8 BOM files and surrounding header whitespace are supported. Unknown labels
and missing queries raise an error rather than silently changing evaluation data.
`--step` must be finite and at least 0.0001. Repeated prompts reuse their embeddings
within one evaluation; repeated labeled pairs still retain their full sample weight.

## Score an independent evaluation

Record a confusion matrix from actual labeled cache decisions:

```python
from semantic_cache.metrics import ClassificationMetrics

scores = ClassificationMetrics(
    true_positives=80, false_positives=2,
    true_negatives=100, false_negatives=18,
)
print(scores.as_dict())
print(scores.f_beta(0.5))  # gives precision more weight than recall
```

Here, a positive decision means serving a cached answer. Precision is correct
served answers divided by all served answers; recall is served reusable examples
divided by all reusable examples. False-positive rate uses all non-reusable
examples as its denominator. Undefined rates return zero in this metrics API.
The threshold tool retains its historical convention of precision 1.0 when no
answers are served, so always inspect its recall and hit rate too.

## Measure vector retrieval

```bash
python benchmarks/vector_search.py --sizes 1000 10000 100000 --queries 100
```

The benchmark uses seeded synthetic vectors, compares IDs and scores with a
full-sort reference, alternates timing order, and prints median timings as JSON.
It excludes provider requests, SQLite, guard checks and LLM generation. Exact
reference agreement is a retrieval check, not semantic answer accuracy. Control
BLAS thread settings consistently when comparing runs, and record the hardware,
Python/NumPy versions and workload. Small candidate sets and tied scores retain
full-sort selection; improvements depend on the candidate distribution.

## Inspect embedding-cache memory usage

```python
from semantic_cache import EmbeddingLRUCache

embeddings = EmbeddingLRUCache(capacity=1000)
print(embeddings.cache_info())
embeddings.resize(500)  # retains the most recently used vectors
embeddings.clear(reset_stats=False)  # release vectors while retaining counters
```

`cache_info()` atomically reports size, capacity, hits, misses and evictions.
Shrinking the cache counts removed entries as evictions. Clearing normally resets
counters; `reset_stats=False` preserves them. These controls apply to this LRU
instance; they do not change SQLite retention or establish semantic accuracy.
