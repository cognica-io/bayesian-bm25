#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Scenario: End-to-end search with per-query calibration and BMW pruning.

Uses ``BayesianBM25Scorer(calibration="query")`` (Sections 2.3-2.5 and
Theorem 2.10 of "From Scores to Evidence") to obtain scale-equivariant,
count-constrained relevance probabilities while keeping ranking and
Block-Max WAND pruning in unsaturated latent ranking-score space.

Requires: pip install bayesian-bm25[scorer]
"""

import numpy as np

from bayesian_bm25.scorer import BayesianBM25Scorer

corpus_texts = [
    "Python is a popular programming language for data science",
    "Machine learning algorithms learn patterns from data",
    "Deep learning is a subset of machine learning using neural networks",
    "Natural language processing helps computers understand human language",
    "Python libraries like scikit-learn make machine learning accessible",
    "Data visualization tools help explore and present data effectively",
    "Neural networks are inspired by the structure of the human brain",
    "Supervised learning requires labeled training data",
    "Unsupervised learning discovers hidden patterns without labels",
    "Transfer learning reuses pretrained models for new tasks",
]

corpus_tokens = [text.lower().split() for text in corpus_texts]

scorer = BayesianBM25Scorer(
    k1=1.2,
    b=0.75,
    method="lucene",
    calibration="query",
    kappa=1.0,
    expected_relevant=2.0,
    ceiling=0.85,
)
scorer.index(corpus_tokens, show_progress=False)

print(f"Indexed {scorer.num_docs} documents (avgdl={scorer.avgdl:.1f} tokens)")

# --- Single query with full explanation ---
query = "machine learning python"
query_tokens = query.lower().split()

result = scorer.retrieve([query_tokens], k=5, explain=True)
print(f"\nQuery: '{query}'")
print(f"{'Rank':>4}  {'Prob':>7}  {'RankScore':>10}  Document")
print("-" * 72)
for rank, (did, p, rs) in enumerate(
    zip(result.doc_ids[0], result.probabilities[0], result.ranking_scores[0], strict=True), 1,
):
    print(f"  {rank:>2}   {float(p):7.4f}  {float(rs):+10.3f}  {corpus_texts[int(did)][:48]}...")

# --- Sub-linear BMW-pruned retrieval in latent ranking-score space ---
pruned_ids, pruned_probs, stats = scorer.retrieve_pruned(
    query_tokens, k=5, block_size=4, intercept_method="factorized",
)
print(
    f"\nBMW pruned top-5: docs={pruned_ids.tolist()} "
    f"(blocks skipped={stats['blocks_skipped']}/{stats['blocks_total']})"
)

# --- Batch queries with unsaturated ranking scores ---
queries = [
    "neural networks brain",
    "data visualization",
    "unsupervised learning patterns",
]
query_tokens_batch = [q.lower().split() for q in queries]
doc_ids, probs = scorer.retrieve(query_tokens_batch, k=3)
print("\nBatch retrieval:")
for q, dids, ps in zip(queries, doc_ids, probs, strict=True):
    print(f"  Query: '{q}'")
    for did, p in zip(dids, ps, strict=True):
        print(f"    P={float(p):.4f}  {corpus_texts[int(did)][:52]}...")

# --- Full-corpus probabilities: verify exact count conservation ---
all_probs = scorer.get_probabilities(query_tokens)
all_rank = scorer.get_ranking_scores(query_tokens)
order = np.argsort(-all_rank, kind="stable")
print(
    f"\nCorpus posterior sum={all_probs.sum():.4f} "
    f"(expected_relevant={scorer.expected_relevant}, ceiling={scorer.ceiling})"
)
print(f"Top-3 by unsaturated ranking score: {order[:3].tolist()}")
