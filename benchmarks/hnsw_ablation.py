#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""HNSW graph-index calibration ablation (Section 4.7, Section 6.10 #4).

Compares exact search, IVF (Proposition 4.17), and HNSW graph statistics:
* ``knn_density_prior`` (k-th neighbor sparsity prior)
* ``hnsw_local_density_prior`` (incident graph edge sparsity prior)
* ``hnsw_trajectory_density_sample`` (terminal search trajectory sample)
* ``hnsw_edge_background_moments`` (graph edge + early trajectory background)
* Log-linear dense calibration in tail units (Section 4.8)

Usage:
    python -m benchmarks.hnsw_ablation --synthetic
    python -m benchmarks.hnsw_ablation -d benchmarks/.cache/beir --dataset scifact
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from bayesian_bm25.calibration_accumulator import CalibrationAccumulator
from bayesian_bm25.calibration_context import CalibrationContext
from bayesian_bm25.index_statistics import (
    hnsw_edge_background_moments,
    hnsw_local_density_prior,
    hnsw_trajectory_density_sample,
)
from bayesian_bm25.query_calibration import calibrate_query
from bayesian_bm25.tail_scale import tail_scale
from bayesian_bm25.vector_probability import (
    VectorProbabilityTransform,
    ivf_density_prior,
    knn_density_prior,
)
from benchmarks.simple_hnsw import SimpleHNSW
from benchmarks.simple_ivf import SimpleIVF


def _ndcg_at_k(ranked_labels: np.ndarray, total_relevant: int, k: int = 10) -> float:
    if total_relevant <= 0:
        return 0.0
    top = ranked_labels[:k]
    discounts = 1.0 / np.log2(np.arange(2, top.size + 2, dtype=np.float64))
    dcg = float(np.sum(top * discounts))
    ideal_k = min(total_relevant, k)
    idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_k + 2, dtype=np.float64))))
    return dcg / idcg if idcg > 0.0 else 0.0


def run_synthetic_ablation(
    *,
    n_docs: int = 600,
    n_queries: int = 40,
    dim: int = 32,
    k: int = 50,
    seed: int = 42,
) -> dict:
    """Evaluate HNSW, IVF, and exact dense calibration on clustered embeddings."""
    rng = np.random.default_rng(seed)
    n_clusters = 15
    centers = rng.normal(0.0, 1.0, size=(n_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    # Unequal cluster sizes create genuine dense vs sparse regions.
    probs = rng.dirichlet(np.full(n_clusters, 0.7))
    assignments = rng.choice(n_clusters, size=n_docs, p=probs)
    embeddings = centers[assignments] + rng.normal(0.0, 0.35, size=(n_docs, dim)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    ivf = SimpleIVF.build(embeddings, n_cells=int(round(math.sqrt(n_docs))), seed=seed)
    hnsw = SimpleHNSW.build(embeddings, m=12, ef_construction=40, ef_search=max(64, k), seed=seed)

    ctx = CalibrationContext(
        reference_population="retrieved_list",
        count_source="supplied",
        slope_source="convention",
        ceiling_source="convention",
    )
    methods = (
        "exact_tail_log_linear",
        "exact_marginal_kde",
        "ivf_prop417_density_prior",
        "hnsw_knn_density_prior",
        "hnsw_local_edge_prior",
        "hnsw_trajectory_sample",
        "hnsw_tail_log_linear",
    )
    accumulators = {name: CalibrationAccumulator(context=ctx) for name in methods}
    ndcgs: dict[str, list[float]] = {name: [] for name in methods}
    recalls: dict[str, list[float]] = {"ivf": [], "hnsw": []}

    non_empty_clusters = np.flatnonzero(np.bincount(assignments, minlength=n_clusters) > 0)
    for _ in range(n_queries):
        cluster = int(rng.choice(non_empty_clusters))
        q_vec = centers[cluster] + rng.normal(0.0, 0.15, size=dim).astype(np.float32)
        q_vec /= np.linalg.norm(q_vec)

        sims = (embeddings @ q_vec).astype(np.float64)
        dists = 1.0 - sims
        # Relevant docs are the closest members of the query's semantic cluster.
        cluster_docs = np.flatnonzero(assignments == cluster)
        rel_count = min(3, cluster_docs.size)
        rel_docs = cluster_docs[np.argsort(dists[cluster_docs])[:rel_count]]
        labels = np.zeros(n_docs, dtype=np.float64)
        labels[rel_docs] = 1.0
        base_rate = rel_count / float(n_docs)

        exact_top = np.argsort(dists)[:k]
        ivf_res = ivf.search(q_vec, k=k, nprobe=max(4, ivf.default_nprobe))
        hnsw_res = hnsw.search(q_vec, k=k, ef_search=max(64, k))

        recalls["ivf"].append(float(np.sum(labels[ivf_res.indices])) / rel_count)
        recalls["hnsw"].append(float(np.sum(labels[hnsw_res.indices])) / rel_count)

        # 1. Exact tail-unit log-linear
        scale_exact = tail_scale(sims[exact_top], k=min(k, 50))
        cal_exact = calibrate_query(
            sims, scale=scale_exact if scale_exact > 0 else None,
            expected_relevant=float(rel_count),
        )
        lo_exact = np.asarray(cal_exact.log_odds(sims[exact_top]), dtype=np.float64)
        accumulators["exact_tail_log_linear"].update(lo_exact, labels[exact_top])
        ndcgs["exact_tail_log_linear"].append(
            _ndcg_at_k(labels[exact_top][np.argsort(-lo_exact)], rel_count)
        )

        # 2. Exact marginal KDE
        vpt_exact = VectorProbabilityTransform.fit_background(
            dists, base_rate=base_rate, background_kind="marginal", background_model="kde",
        )
        lo_kde = np.asarray(
            vpt_exact.calibrate(dists[exact_top], return_log_odds=True), dtype=np.float64,
        )
        accumulators["exact_marginal_kde"].update(lo_kde, labels[exact_top])
        ndcgs["exact_marginal_kde"].append(
            _ndcg_at_k(labels[exact_top][np.argsort(-lo_kde)], rel_count)
        )

        # 3. IVF Proposition 4.17 + cell density prior (monotone rank-preserving)
        mu_ivf, sigma_ivf = ivf.query_background(ivf_res)
        vpt_ivf = VectorProbabilityTransform(mu_ivf, sigma_ivf, base_rate=base_rate)
        ivf_prior = ivf_density_prior(ivf_res.cell_populations, ivf.avg_population)
        lo_ivf = np.asarray(
            vpt_ivf.calibrate(
                1.0 - ivf_res.scores, density_prior=ivf_prior, monotone=True,
                return_log_odds=True,
            ),
            dtype=np.float64,
        )
        accumulators["ivf_prop417_density_prior"].update(lo_ivf, labels[ivf_res.indices])
        ndcgs["ivf_prop417_density_prior"].append(
            _ndcg_at_k(labels[ivf_res.indices][np.argsort(-lo_ivf)], rel_count)
        )

        # 4. HNSW k-NN density prior with outer-trajectory + graph-edge background
        sorted_vis = np.sort(hnsw_res.visited_distances)
        outer_vis = sorted_vis[sorted_vis.size // 2 :]
        mu_hnsw, sigma_hnsw = hnsw_edge_background_moments(
            hnsw.edge_distances,
            query_distances=outer_vis,
            query_weight=0.85,
        )
        vpt_hnsw = VectorProbabilityTransform(mu_hnsw, sigma_hnsw, base_rate=base_rate)
        k_prior = knn_density_prior(hnsw_res.kth_distances, hnsw.global_median_kth)
        lo_knn = np.asarray(
            vpt_hnsw.calibrate(
                hnsw_res.distances, density_prior=k_prior, monotone=True,
                return_log_odds=True,
            ),
            dtype=np.float64,
        )
        accumulators["hnsw_knn_density_prior"].update(lo_knn, labels[hnsw_res.indices])
        ndcgs["hnsw_knn_density_prior"].append(
            _ndcg_at_k(labels[hnsw_res.indices][np.argsort(-lo_knn)], rel_count)
        )

        # 5. HNSW local edge sparsity prior
        e_prior = hnsw_local_density_prior(
            hnsw_res.local_edge_distances, hnsw.global_median_edge,
        )
        lo_edge = np.asarray(
            vpt_hnsw.calibrate(
                hnsw_res.distances, density_prior=e_prior, monotone=True,
                return_log_odds=True,
            ),
            dtype=np.float64,
        )
        accumulators["hnsw_local_edge_prior"].update(lo_edge, labels[hnsw_res.indices])
        ndcgs["hnsw_local_edge_prior"].append(
            _ndcg_at_k(labels[hnsw_res.indices][np.argsort(-lo_edge)], rel_count)
        )

        # 6. HNSW local trajectory density sample
        traj_sample = hnsw_trajectory_density_sample(
            hnsw_res.visited_distances, terminal_fraction=0.35, min_samples=10,
        )
        lo_traj = np.asarray(
            vpt_hnsw.calibrate_with_sample(
                hnsw_res.distances, traj_sample, monotone=True, return_log_odds=True,
            ),
            dtype=np.float64,
        )
        accumulators["hnsw_trajectory_sample"].update(lo_traj, labels[hnsw_res.indices])
        ndcgs["hnsw_trajectory_sample"].append(
            _ndcg_at_k(labels[hnsw_res.indices][np.argsort(-lo_traj)], rel_count)
        )

        # 7. HNSW tail-unit log-linear (using visited distances as background proxy)
        scale_hnsw = tail_scale(hnsw_res.scores, k=min(hnsw_res.scores.size, 50))
        cal_hnsw = calibrate_query(
            sims,
            scale=scale_hnsw if scale_hnsw > 0 else None,
            expected_relevant=float(rel_count),
        )
        lo_hnsw_ll = np.asarray(cal_hnsw.log_odds(hnsw_res.scores), dtype=np.float64)
        accumulators["hnsw_tail_log_linear"].update(lo_hnsw_ll, labels[hnsw_res.indices])
        ndcgs["hnsw_tail_log_linear"].append(
            _ndcg_at_k(labels[hnsw_res.indices][np.argsort(-lo_hnsw_ll)], rel_count)
        )

    summary = {}
    for name in methods:
        stats = accumulators[name].summary()
        summary[name] = {
            "ndcg@10": float(np.mean(ndcgs[name])),
            "log_loss_skill": stats["log_loss_skill"],
            "count_ratio": stats["count_ratio"],
            "calibration_slope": stats["calibration_slope"],
            "ece": stats["ece"],
        }
    return {
        "mode": "synthetic",
        "n_docs": n_docs,
        "n_queries": n_queries,
        "dim": dim,
        "ivf_recall@k": float(np.mean(recalls["ivf"])),
        "hnsw_recall@k": float(np.mean(recalls["hnsw"])),
        "methods": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic clustered ablation")
    parser.add_argument("--n-docs", type=int, default=600)
    parser.add_argument("--n-queries", type=int, default=40)
    parser.add_argument("-o", "--output", type=str, default=None)
    args = parser.parse_args()

    result = run_synthetic_ablation(n_docs=args.n_docs, n_queries=args.n_queries)
    print(f"IVF recall@k={result['ivf_recall@k']:.3f}, HNSW recall@k={result['hnsw_recall@k']:.3f}")
    print(f"{'Method':<28} {'NDCG@10':>8} {'Skill':>8} {'CntRat':>8} {'Slope':>8} {'ECE':>8}")
    for name, row in result["methods"].items():
        print(
            f"{name:<28} {row['ndcg@10']:8.4f} {row['log_loss_skill']:+8.3f}"
            f" {row['count_ratio']:8.3f} {row['calibration_slope']:8.3f} {row['ece']:8.4f}"
        )
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="ascii")


if __name__ == "__main__":
    main()
