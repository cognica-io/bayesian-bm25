#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Frozen-design out-of-domain holdout evaluation (Section 6.10 #6, #9).

Locks every design parameter chosen on the five development BEIR collections
(ArguAna, FiQA, NFCorpus, SciDocs, SciFact) before evaluating unseen BEIR
collections (e.g. trec-covid, webis-touche2020, dbpedia-entity,
climate-fever, hotpotqa) or alternative dense encoders:

* Text identity: exact ``(title, body)`` and exact query text;
* Retrieval depth: 1000 per channel;
* Dense unit: mean-excess tail scale at depth 100 (Section 4.8);
* Fusion: pooled log-odds (rho=0.5) and additive tail-unit fusion;
* Calibration grids: 12 ceilings, 13 slopes, 30 sure / 90 stratified draws;
* No hyperparameter is tuned on the holdout collection.

Usage:
    python -m benchmarks.additional.holdout_eval --synthetic
    python -m benchmarks.additional.holdout_eval -d <beir-dir> --datasets trec-covid
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bayesian_bm25.calibration_accumulator import CalibrationAccumulator
from bayesian_bm25.calibration_context import CalibrationContext
from bayesian_bm25.count_calibration import calibrate_count
from bayesian_bm25.hybrid_pipeline import HybridEvidencePipeline
from bayesian_bm25.judgment_calibration import (
    DEFAULT_CEILING_GRID,
    DEFAULT_SLOPE_GRID,
    estimate_ceiling_from_judgments,
    fit_ceiling_and_slope,
    select_judgment_strata,
)

DEVELOPMENT_COLLECTIONS = frozenset({"arguana", "fiqa", "nfcorpus", "scidocs", "scifact"})

FROZEN_PROTOCOL = {
    "protocol_name": "from_scores_to_evidence_frozen_v1",
    "identity": "text",
    "retrieve_k": 1000,
    "tail_depth": 100,
    "lexical_kappa": 1.0,
    "dense_kappa": 1.0,
    "pooling_alpha": 0.5,
    "sure_threshold": 0.9,
    "strata_thresholds": [0.9, 0.3, 0.03],
    "per_stratum_budget": 30,
    "ceilings": DEFAULT_CEILING_GRID.tolist(),
    "slopes": DEFAULT_SLOPE_GRID.tolist(),
}


def protocol_fingerprint() -> str:
    """SHA-256 hash proving the evaluation design is locked before running."""
    blob = json.dumps(FROZEN_PROTOCOL, sort_keys=True, ensure_ascii=True).encode("ascii")
    return hashlib.sha256(blob).hexdigest()


def _ndcg_at_10(scores: np.ndarray, labels: np.ndarray) -> float:
    total_rel = int(np.sum(labels > 0.0))
    if total_rel <= 0:
        return 0.0
    top = labels[np.argsort(-scores, kind="stable")[:10]]
    discounts = 1.0 / np.log2(np.arange(2, top.size + 2, dtype=np.float64))
    dcg = float(np.sum((top > 0.0) * discounts))
    ideal_k = min(total_rel, 10)
    idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_k + 2, dtype=np.float64))))
    return dcg / idcg if idcg > 0.0 else 0.0


def evaluate_frozen_queries(
    bm25_per_query: list[np.ndarray],
    dense_per_query: list[np.ndarray],
    labels_per_query: list[np.ndarray],
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> dict:
    """Run the locked protocol on an arbitrary collection of query score vectors."""
    n_queries = len(bm25_per_query)
    if n_queries < n_folds:
        raise ValueError("need at least n_folds queries")

    rng = np.random.default_rng(seed)
    folds = np.empty(n_queries, dtype=np.int64)
    folds[rng.permutation(n_queries)] = np.arange(n_queries) % n_folds

    pipeline = HybridEvidencePipeline(
        expected_relevant=1.0,
        ceiling=1.0,
        fusion="pooled",
        alpha=FROZEN_PROTOCOL["pooling_alpha"],
        post_fusion_consistency=True,
        dense_unit="tail",
        tail_depth=FROZEN_PROTOCOL["tail_depth"],
    )

    fused_evidences: list[np.ndarray] = []
    ranking_ndcg = {"bm25": [], "dense": [], "pooled_tail": []}
    for bm25, dense, y in zip(bm25_per_query, dense_per_query, labels_per_query, strict=True):
        res, _, _ = pipeline.fuse_lexical_dense(bm25, dense, expected_relevant=1.0)
        fused_evidences.append(res.fused_evidence)
        ranking_ndcg["bm25"].append(_ndcg_at_10(bm25, y))
        ranking_ndcg["dense"].append(_ndcg_at_10(dense, y))
        ranking_ndcg["pooled_tail"].append(_ndcg_at_10(res.ranking_scores, y))

    ctx_head = CalibrationContext(
        reference_population="top10",
        count_source="training_mean",
        slope_source="frozen_protocol",
        ceiling_source="judgments",
    )
    acc_base = CalibrationAccumulator(context=ctx_head)
    acc_sure = CalibrationAccumulator(context=ctx_head)
    acc_strat = CalibrationAccumulator(context=ctx_head)

    for fold in range(n_folds):
        train_idx = np.flatnonzero(folds != fold)
        test_idx = np.flatnonzero(folds == fold)
        mean_count = float(np.mean([np.sum(labels_per_query[i]) for i in train_idx]))
        mean_count = max(mean_count, 1e-3)

        # Collect baseline probabilities on training queries to sample judgments.
        train_probs = []
        train_labels = []
        train_q = []
        train_d = []
        for pos, qi in enumerate(train_idx):
            ev = fused_evidences[int(qi)]
            cal = calibrate_count(ev, mean_count)
            probs = np.asarray(cal.probability(ev), dtype=np.float64)
            train_probs.append(probs)
            train_labels.append(labels_per_query[int(qi)])
            train_q.append(np.full(ev.size, pos, dtype=np.int64))
            train_d.append(np.arange(ev.size, dtype=np.int64))

        flat_p = np.concatenate(train_probs)
        flat_y = np.concatenate(train_labels)
        flat_q = np.concatenate(train_q)
        flat_d = np.concatenate(train_d)
        strata = select_judgment_strata(
            flat_p,
            thresholds=FROZEN_PROTOCOL["strata_thresholds"],
            per_stratum=FROZEN_PROTOCOL["per_stratum_budget"],
            seed=seed + fold,
        )

        sure_idx = strata["sure"]
        sure_fit = estimate_ceiling_from_judgments(flat_y[sure_idx])
        strat_idx = strata["stratified"]
        strat_fit = fit_ceiling_and_slope(
            [fused_evidences[int(qi)] for qi in train_idx],
            flat_q[strat_idx],
            flat_d[strat_idx],
            flat_y[strat_idx],
            mean_count,
        )

        for qi in test_idx:
            ev = fused_evidences[int(qi)]
            y = labels_per_query[int(qi)]
            head = np.argsort(-ev, kind="stable")[:10]

            cal_base = calibrate_count(ev, mean_count, ceiling=1.0)
            acc_base.update(cal_base.log_odds(ev[head]), y[head])

            omega_sure = sure_fit.ceiling if sure_fit.available and sure_fit.ceiling else 1.0
            cal_sure = calibrate_count(ev, mean_count, ceiling=omega_sure)
            acc_sure.update(cal_sure.log_odds(ev[head]), y[head])

            omega_st = strat_fit.ceiling if strat_fit.available and strat_fit.ceiling else 1.0
            slope_st = strat_fit.slope if strat_fit.available and strat_fit.slope else 1.0
            cal_st = calibrate_count(slope_st * ev, mean_count, ceiling=omega_st)
            acc_strat.update(cal_st.log_odds(slope_st * ev[head]), y[head])

    return {
        "protocol_fingerprint": protocol_fingerprint(),
        "n_queries": n_queries,
        "ranking_ndcg@10": {k: float(np.mean(v)) for k, v in ranking_ndcg.items()},
        "head_calibration": {
            "theorem_3_7": acc_base.summary(),
            "ceiling_30_sure": acc_sure.summary(),
            "ceiling_slope_90_stratified": acc_strat.summary(),
        },
    }


def run_synthetic_holdout(
    *, n_queries: int = 30, n_docs: int = 400, true_ceiling: float = 0.55, seed: int = 123,
) -> dict:
    """Synthetic holdout collection verifying the full frozen evaluation loop."""
    rng = np.random.default_rng(seed)
    bm25_list, dense_list, label_list = [], [], []
    for _ in range(n_queries):
        latent = rng.normal(0.0, 1.0, size=n_docs)
        # Sparse lexical scores (zero-inflated) + Gaussian-bulk / heavy-tail dense.
        bm25 = np.where(
            (latent > 1.5) | (rng.random(n_docs) < 0.30),
            np.maximum(0.0, 4.0 + 2.8 * latent + rng.normal(0.0, 0.5, size=n_docs)),
            0.0,
        )
        dense = np.clip(0.35 + 0.16 * latent + rng.normal(0.0, 0.06, size=n_docs), -1.0, 1.0)
        # Generate judged relevance with a genuine ceiling < 1.
        standout = 1.0 / (1.0 + np.exp(-(2.8 * latent - 5.2)))
        y = (rng.random(n_docs) < true_ceiling * standout).astype(np.float64)
        if np.sum(y) == 0.0:
            y[int(np.argmax(latent))] = 1.0
        bm25_list.append(bm25)
        dense_list.append(dense)
        label_list.append(y)
    result = evaluate_frozen_queries(bm25_list, dense_list, label_list, seed=seed)
    result["dataset"] = "synthetic_holdout"
    result["out_of_domain"] = True
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("-d", "--beir-dir", type=str, default=None)
    parser.add_argument("--datasets", nargs="+", default=["trec-covid"])
    parser.add_argument("--model", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--allow-dev-datasets", action="store_true")
    parser.add_argument("-o", "--output", type=str, default=None)
    args = parser.parse_args()

    if args.synthetic or args.beir_dir is None:
        output = run_synthetic_holdout()
    else:
        from benchmarks.prepared_dataset import prepare_dataset
        from benchmarks.query_signals import query_signals

        results = {}
        for name in args.datasets:
            if name in DEVELOPMENT_COLLECTIONS and not args.allow_dev_datasets:
                raise ValueError(
                    f"{name!r} is one of the five development collections; pass an unseen "
                    "holdout collection or --allow-dev-datasets explicitly"
                )
            prepared = prepare_dataset(
                str(Path(args.beir_dir) / name),
                name,
                args.model,
                str(Path(args.beir_dir) / ".cache" / "embeddings"),
                identity=FROZEN_PROTOCOL["identity"],
            )
            bm25_list, dense_list, label_list = [], [], []
            for qi in range(prepared.n_queries):
                sig = query_signals(prepared, qi, FROZEN_PROTOCOL["retrieve_k"])
                bm25_list.append(sig.bm25)
                dense_list.append(sig.dense)
                label_list.append(sig.labels)
            results[name] = evaluate_frozen_queries(bm25_list, dense_list, label_list)
        output = {
            "protocol_fingerprint": protocol_fingerprint(),
            "model": args.model,
            "datasets": results,
        }

    print(json.dumps(output, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(output, indent=2), encoding="ascii")


if __name__ == "__main__":
    main()
