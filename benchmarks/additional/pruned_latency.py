#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Pruned BMW and ANN calibration latency vs accuracy benchmark (Section 6.10 #10).

Extends ``benchmarks/additional/calibration_cost.py`` beyond exhaustive
scoring by measuring real Block-Max WAND block-skipping pruning
(``BayesianBM25Scorer.retrieve_pruned``) under both:

1. ``factorized`` O(|q|) index-statistics calibration (Section 3.3 level 3);
2. ``tail_sample`` pruned top-k + uniform tail sample (Section 3.3 level 2);
3. ``exact`` exhaustive scoring + exact count root (Section 3.3 level 1);
4. IVF query-background moment composition (Proposition 4.17) + tail-unit
   dense calibration vs KDE density ratio.

Usage:
    python -m benchmarks.additional.pruned_latency --synthetic
    python -m benchmarks.additional.pruned_latency -d benchmarks/.cache/beir --dataset scifact
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from bayesian_bm25.scorer import BayesianBM25Scorer
from bayesian_bm25.tail_scale import tail_scale
from benchmarks.simple_ivf import SimpleIVF


def _summary_ms(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def run_pruned_latency(
    corpus_tokens: list[list[str]],
    queries: list[list[str]],
    *,
    embeddings: np.ndarray | None = None,
    query_embeddings: np.ndarray | None = None,
    k: int = 10,
    block_size: int = 128,
    tail_sample_size: int = 500,
    expected_relevant: float = 1.0,
    ceiling: float = 0.6,
) -> dict:
    """Measure exact vs BMW-pruned lexical and IVF dense calibration latency."""
    t0 = time.perf_counter()
    scorer = BayesianBM25Scorer(
        k1=1.2,
        b=0.75,
        method="lucene",
        calibration="query",
        expected_relevant=expected_relevant,
        ceiling=ceiling,
    )
    scorer.index(corpus_tokens, show_progress=False)
    scorer.build_block_max_index(block_size=block_size)
    lexical_setup_ms = 1000.0 * (time.perf_counter() - t0)

    exact_ms: list[float] = []
    factorized_ms: list[float] = []
    tail_ms: list[float] = []
    skip_rates: list[float] = []
    factorized_offset_err: list[float] = []
    tail_offset_err: list[float] = []
    topk_exact_matches = 0

    for qi, q_tokens in enumerate(queries):
        t_start = time.perf_counter()
        exact_res = scorer.retrieve([q_tokens], k=k, explain=True)
        exact_ms.append(1000.0 * (time.perf_counter() - t_start))
        exact_ids = exact_res.doc_ids[0]
        exact_cal = exact_res.calibrations[0]

        t_start = time.perf_counter()
        fact_ids, _, fact_stats = scorer.retrieve_pruned(
            q_tokens,
            k=k,
            block_size=block_size,
            intercept_method="factorized",
        )
        factorized_ms.append(1000.0 * (time.perf_counter() - t_start))
        skip_rates.append(float(fact_stats["skip_rate"]))
        fact_cal = fact_stats["calibration"]
        factorized_offset_err.append(float(fact_cal.offset - exact_cal.offset))

        t_start = time.perf_counter()
        tail_ids, _, tail_stats = scorer.retrieve_pruned(
            q_tokens,
            k=k,
            block_size=block_size,
            intercept_method="tail_sample",
            tail_sample_size=tail_sample_size,
            seed=42 + qi,
        )
        tail_ms.append(1000.0 * (time.perf_counter() - t_start))
        tail_cal = tail_stats["calibration"]
        tail_offset_err.append(float(tail_cal.offset - exact_cal.offset))

        if np.array_equal(exact_ids, fact_ids) and np.array_equal(exact_ids, tail_ids):
            topk_exact_matches += 1

    payload: dict = {
        "n_docs": len(corpus_tokens),
        "n_queries": len(queries),
        "k": k,
        "block_size": block_size,
        "tail_sample_size": tail_sample_size,
        "lexical_setup_ms": lexical_setup_ms,
        "topk_exact_match_rate": topk_exact_matches / max(len(queries), 1),
        "bmw_mean_skip_rate": float(np.mean(skip_rates)),
        "exact_exhaustive": _summary_ms(exact_ms),
        "pruned_factorized": _summary_ms(factorized_ms),
        "pruned_tail_sample": _summary_ms(tail_ms),
        "factorized_offset_abs_err_mean": float(np.mean(np.abs(factorized_offset_err))),
        "tail_sample_offset_abs_err_mean": float(np.mean(np.abs(tail_offset_err))),
    }

    if embeddings is not None and query_embeddings is not None:
        t_ivf = time.perf_counter()
        ivf = SimpleIVF.build(
            embeddings,
            n_cells=max(4, int(round(math.sqrt(len(embeddings))))),
            seed=42,
        )
        ivf_setup_ms = 1000.0 * (time.perf_counter() - t_ivf)
        ivf_query_ms: list[float] = []
        ivf_bg_err: list[float] = []
        for q_vec in query_embeddings:
            t_q = time.perf_counter()
            res = ivf.search(q_vec, k=min(100, len(embeddings)))
            mu_ivf, _ = ivf.query_background(res)
            _ = tail_scale(res.scores, k=min(100, len(res.scores)))
            ivf_query_ms.append(1000.0 * (time.perf_counter() - t_q))
            exact_mu = float(np.mean(1.0 - (ivf.embeddings @ (q_vec / np.linalg.norm(q_vec)))))
            ivf_bg_err.append(abs(mu_ivf - exact_mu))
        payload["ivf_setup_ms"] = ivf_setup_ms
        payload["ivf_search_and_moments"] = _summary_ms(ivf_query_ms)
        payload["ivf_mean_distance_abs_err"] = float(np.mean(ivf_bg_err))

    return payload


def run_synthetic(
    *,
    n_docs: int = 4000,
    n_queries: int = 30,
    vocab_size: int = 1200,
    dim: int = 64,
    seed: int = 42,
) -> dict:
    """Synthetic Zipfian corpus + clustered vectors for fast latency checks."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
    zipf = (1.0 / (ranks**1.05))
    zipf /= np.sum(zipf)
    vocab = [f"t{i}" for i in range(vocab_size)]
    corpus = [
        [vocab[i] for i in rng.choice(vocab_size, size=int(rng.integers(15, 45)), p=zipf)]
        for _ in range(n_docs)
    ]
    queries = [
        [vocab[i] for i in rng.choice(vocab_size, size=int(rng.integers(2, 6)), p=zipf)]
        for _ in range(n_queries)
    ]
    emb = rng.normal(0.0, 1.0, size=(n_docs, dim)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    q_emb = rng.normal(0.0, 1.0, size=(n_queries, dim)).astype(np.float32)
    q_emb /= np.linalg.norm(q_emb, axis=1, keepdims=True)
    return run_pruned_latency(
        corpus, queries, embeddings=emb, query_embeddings=q_emb, tail_sample_size=400,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("-d", "--beir-dir", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="scifact")
    parser.add_argument("--query-limit", type=int, default=50)
    parser.add_argument("-o", "--output", type=str, default=None)
    args = parser.parse_args()

    if args.synthetic or args.beir_dir is None:
        result = run_synthetic()
    else:
        from benchmarks.hybrid_beir import load_beir_dataset, tokenize_texts

        data = load_beir_dataset(str(Path(args.beir_dir) / args.dataset), identity="text")
        corpus_tokens = tokenize_texts(data["corpus_texts"])
        query_tokens = tokenize_texts(data["query_texts"][: args.query_limit])
        result = run_pruned_latency(corpus_tokens, query_tokens)

    print(json.dumps(result, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="ascii")


if __name__ == "__main__":
    main()
