#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Scenario: Cross-query probability thresholding with per-query calibration.

Demonstrates Section 3.3 and Section 6.6 (Proposition 6.1) of "From Scores
to Evidence":

* A query-independent (corpus-level) monotone transform cannot improve
  threshold transfer over raw BM25 scores: every fixed probability threshold
  corresponds to a single fixed raw-score threshold.
* Per-query calibration (``calibration="query"``) standardizes each query's
  score scale and solves an offset from the count constraint
  ``sum_d P(R=1 | s_d) = expected_relevant``, so thresholds adapt across
  short and long queries and guarantee at most ``expected_relevant / p``
  admitted documents above threshold ``p``.

Requires: pip install bayesian-bm25[scorer]
"""

from bayesian_bm25.scorer import BayesianBM25Scorer

# --- Build index ---
corpus_texts = [
    "the quick brown fox jumps over the lazy dog",
    "a fox in the wild hunts for food near the forest",
    "the dog sleeps peacefully by the warm fireplace",
    "quick sort is a fast sorting algorithm in computer science",
    "brown sugar is used in many traditional baking recipes",
    "the lazy programmer automated every build and test step",
    "a wild fox was spotted near the river at dawn",
    "dogs are loyal companions to humans across cultures",
    "the sorting algorithm runs in linear logarithmic time",
    "baking bread requires patience temperature control and practice",
]

corpus_tokens = [text.lower().split() for text in corpus_texts]
scorer = BayesianBM25Scorer(
    k1=1.2,
    b=0.75,
    method="lucene",
    calibration="query",
    kappa=1.0,
    expected_relevant=2.0,
)
scorer.index(corpus_tokens, show_progress=False)

# --- Query and bucket results by modeled relevance probability ---
query = "fox"
query_tokens = query.lower().split()
probs = scorer.get_probabilities(query_tokens)
ranking = scorer.get_ranking_scores(query_tokens)

HIGH_THRESHOLD = 0.50
LOW_THRESHOLD = 0.25

print(f"Query: '{query}' (sum of posteriors = {probs.sum():.4f})\n")
for label, lo, hi in (
    ("High confidence", HIGH_THRESHOLD, 1.01),
    ("Medium confidence", LOW_THRESHOLD, HIGH_THRESHOLD),
    ("Low confidence", 0.0, LOW_THRESHOLD),
):
    bucket = [
        (i, float(probs[i]), float(ranking[i]))
        for i in range(len(probs))
        if lo <= probs[i] < hi
    ]
    bucket.sort(key=lambda item: -item[2])
    print(f"{label} ({lo:.2f} <= P < {min(hi, 1.0):.2f}):")
    for did, p, r_score in bucket[:4]:
        print(f"  P={p:.4f} (rank_score={r_score:+.2f})  {corpus_texts[did]}")
    print()

# --- Cross-query thresholding across short and long queries ---
# Under the count constraint, at most expected_relevant / threshold docs
# can pass any threshold p, regardless of query length.
print("=" * 64)
print(
    f"Cross-query thresholding at P >= {LOW_THRESHOLD:.2f} "
    f"(cardinality bound <= {scorer.expected_relevant / LOW_THRESHOLD:.1f} docs):\n"
)

queries = [
    "fox",
    "dog",
    "fast sorting algorithm computer science",
]
for q in queries:
    q_tokens = q.lower().split()
    q_probs = scorer.get_probabilities(q_tokens)
    q_rank = scorer.get_ranking_scores(q_tokens)
    admitted = [
        (i, float(q_probs[i]), float(q_rank[i]))
        for i in range(len(q_probs))
        if q_probs[i] >= LOW_THRESHOLD
    ]
    admitted.sort(key=lambda item: -item[2])
    print(f"  '{q}' -> {len(admitted)} admitted (total mass={q_probs.sum():.3f})")
    for did, p, _ in admitted:
        print(f"    P={p:.4f}  {corpus_texts[did][:55]}")
