#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Scenario: Multi-field search with count-constrained evidence pooling.

Uses ``MultiFieldScorer(calibration="query")`` so that:

* Every field produces prior-free evidence for all documents (including
  non-matching fields at score zero, avoiding the missing-signal offset
  bias of Remark 3.10 and Section 5.6);
* Field correlation is accounted for via ``alpha="correlation"``
  (Theorem 5.8);
* One final corpus count constraint and relevance ceiling are solved after
  pooling across fields.

Requires: pip install bayesian-bm25[scorer]
"""

from bayesian_bm25 import MultiFieldScorer

raw_documents = [
    (
        "introduction to machine learning",
        "machine learning is a branch of artificial intelligence "
        "that focuses on building systems that learn from data",
    ),
    (
        "deep learning with neural networks",
        "deep learning uses multiple layers of neural networks "
        "to model complex patterns in large datasets",
    ),
    (
        "python programming basics",
        "python is a versatile programming language used in "
        "web development data science and machine learning",
    ),
    (
        "data science workflow",
        "a typical data science project involves data collection "
        "cleaning analysis visualization and machine learning",
    ),
    (
        "natural language processing overview",
        "natural language processing uses machine learning "
        "to help computers understand and generate human language",
    ),
    (
        "computer vision applications",
        "computer vision applies deep learning to image recognition "
        "object detection and video analysis",
    ),
]
documents = [{"title": title.split(), "body": body.split()} for title, body in raw_documents]

scorer = MultiFieldScorer(
    fields=["title", "body"],
    field_weights={"title": 0.4, "body": 0.6},
    alpha="correlation",
    k1=1.2,
    b=0.75,
    method="lucene",
    calibration="query",
    expected_relevant=1.5,
    ceiling=0.8,
)
scorer.index(documents, show_progress=False)

query_tokens = ["machine", "learning"]
result = scorer.retrieve(query_tokens, k=len(documents), explain=True)

print(f"Query: '{' '.join(query_tokens)}'")
print(f"Sum of corpus probabilities: {scorer.get_probabilities(query_tokens).sum():.4f}")
print(f"{'Rank':>4}  {'Doc':>3}  {'Prob':>7}  {'RankScore':>10}  Title")
print("-" * 68)
for rank, (did, prob, r_score) in enumerate(
    zip(result.doc_ids[0], result.probabilities[0], result.ranking_scores[0], strict=True), 1,
):
    title = " ".join(documents[int(did)]["title"])
    print(f"  {rank:>2}   {int(did):>3}  {float(prob):7.4f}  {float(r_score):+10.3f}  {title}")

# Per-query override without rebuilding the index:
doc_ids_tight, probs_tight = scorer.retrieve(
    query_tokens, k=3, expected_relevant=1.0, ceiling=0.6,
)
print(
    f"\nWith query override (expected_relevant=1.0, ceiling=0.6): "
    f"top-3 docs={doc_ids_tight.tolist()}, probs={[round(float(p), 4) for p in probs_tight]}"
)
