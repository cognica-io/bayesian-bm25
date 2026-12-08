#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Multi-signal (3+) correlation-aware fusion, eliteness ceilings, and answerability benchmark.

Evaluates Theorem 4.2 (including unequal/correlated signals where
``r > tau_2 / tau_1`` yields a negative optimal noise-cancelling weight),
Theorem 4.3, Remark 2.15 (pre-fusion eliteness vs. post-fusion judgment
ceilings), and Remark 2.7 / Section 6.2 (mass-sharing top-1 inversion on
unanswerable queries and answerability gating) across four signals:

1. Lexical BM25 (zero-inflated, non-match evidence retained)
2. Dense similarity (tail units, Section 3.5)
3. Neural reranker (Platt-calibrated log-odds)
4. Correlated weak/noisy auxiliary signal (testing Theorem 4.2 subtraction)

Usage:
    python -m benchmarks.multi_signal_fusion
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bayesian_bm25.calibration import PlattCalibrator
from bayesian_bm25.calibration_accumulator import CalibrationAccumulator
from bayesian_bm25.calibration_context import CalibrationContext
from bayesian_bm25.hybrid_pipeline import HybridEvidencePipeline
from bayesian_bm25.query_prior import ConstantQueryPriorProvider, QueryPrior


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


def _binary_auroc(scores: list[float], labels: list[int]) -> float | None:
    """Exact AUROC for separating answerable (1) from unanswerable (0) queries."""
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def run_multi_signal_benchmark(
    *,
    n_queries: int = 50,
    n_docs: int = 400,
    unanswerable_fraction: float = 0.2,
    seed: int = 42,
) -> dict:
    """Compare additive, sqrt(n), correlation-pooled, and Gaussian 4-signal fusion."""
    rng = np.random.default_rng(seed)

    # Fit a Platt calibrator for the simulated neural reranker on held-out pairs.
    cal_x = rng.normal(0.0, 1.0, size=2000)
    cal_y = (rng.random(2000) < 1.0 / (1.0 + np.exp(-(2.2 * cal_x - 3.5)))).astype(np.float64)
    reranker_cal = PlattCalibrator()
    reranker_cal.fit(cal_x, cal_y)
    reranker_prior = float(np.log(np.mean(cal_y) / (1.0 - np.mean(cal_y))))

    pipelines = {
        "additive_rho1": HybridEvidencePipeline(
            expected_relevant=2.0, fusion="additive", post_fusion_consistency=False,
        ),
        "pooled_sqrt_n": HybridEvidencePipeline(
            expected_relevant=2.0, fusion="pooled", alpha="auto", post_fusion_consistency=True,
        ),
        "pooled_correlation": HybridEvidencePipeline(
            expected_relevant=2.0, fusion="pooled", alpha="correlation",
            post_fusion_consistency=True,
        ),
        "gaussian_theorem_4_2": HybridEvidencePipeline(
            expected_relevant=2.0, fusion="gaussian", post_fusion_consistency=True,
        ),
        "gaussian_with_ceiling_and_gate": HybridEvidencePipeline(
            expected_relevant=2.0,
            ceiling=0.7,
            lexical_ceiling=0.85,
            dense_ceiling=0.85,
            fusion="gaussian",
            post_fusion_consistency=True,
            prior_provider=ConstantQueryPriorProvider(
                QueryPrior.from_count(
                    2.0,
                    answerable_probability=1.0 - unanswerable_fraction,
                    ceiling=0.7,
                )
            ),
        ),
    }

    ctx = CalibrationContext(
        reference_population="corpus",
        count_source="supplied",
        slope_source="convention",
        ceiling_source="supplied",
    )
    accs = {name: CalibrationAccumulator(context=ctx) for name in pipelines}
    ndcgs: dict[str, list[float]] = {name: [] for name in pipelines}
    avg_effective_signals: dict[str, list[float]] = {name: [] for name in pipelines}
    max_probs: dict[str, list[float]] = {name: [] for name in pipelines}
    answerable_flags: list[int] = []
    saw_negative_gaussian_weight = False

    for qi in range(n_queries):
        answerable = rng.random() >= unanswerable_fraction
        answerable_flags.append(1 if answerable else 0)
        # Latent relevance + shared confounding noise across signals.
        shared_noise = rng.normal(0.0, 0.8, size=n_docs)
        y = np.zeros(n_docs, dtype=np.float64)
        if answerable:
            rel_idx = rng.choice(n_docs, size=2, replace=False)
            y[rel_idx] = 1.0

        bm25 = np.where(
            (y > 0) | (rng.random(n_docs) < 0.35),
            np.maximum(0.0, 3.0 + 3.2 * y + 0.9 * shared_noise + rng.normal(0.0, 1.0, n_docs)),
            0.0,
        )
        dense = np.clip(
            0.3 + 0.32 * y + 0.10 * shared_noise + rng.normal(0.0, 0.12, n_docs), -1.0, 1.0,
        )
        reranker_raw = 2.0 * y + 0.5 * shared_noise + rng.normal(0.0, 0.8, n_docs)
        reranker_lo = np.asarray(reranker_cal.log_odds(reranker_raw), dtype=np.float64)
        # Weak auxiliary signal heavily correlated with shared_noise (noise canceller).
        weak_aux = 0.2 * y + 1.2 * shared_noise + rng.normal(0.0, 0.3, n_docs)

        for name, pipe in pipelines.items():
            res, _, _ = pipe.fuse_lexical_dense(
                bm25,
                dense,
                extra_signals={"reranker": reranker_lo, "weak_aux": weak_aux},
                extra_source_priors={"reranker": reranker_prior},
                query=f"q-{qi}",
            )
            accs[name].update(res.posterior_log_odds, y)
            if answerable:
                ndcgs[name].append(_ndcg_at_10(res.ranking_scores, y))
            avg_effective_signals[name].append(res.effective_signals)
            max_probs[name].append(float(np.max(res.probabilities)))
            if (
                name == "gaussian_theorem_4_2"
                and res.fusion_coefficients is not None
                and np.any(res.fusion_coefficients < 0.0)
            ):
                saw_negative_gaussian_weight = True

    rows = {}
    for name in pipelines:
        s = accs[name].summary()
        ans_max = [p for p, f in zip(max_probs[name], answerable_flags, strict=True) if f == 1]
        unans_max = [p for p, f in zip(max_probs[name], answerable_flags, strict=True) if f == 0]
        rows[name] = {
            "ndcg@10_answerable": float(np.mean(ndcgs[name])) if ndcgs[name] else 0.0,
            "log_loss_skill": s["log_loss_skill"],
            "count_ratio": s["count_ratio"],
            "calibration_slope": s["calibration_slope"],
            "mean_effective_signals": float(np.mean(avg_effective_signals[name])),
            "mean_max_prob_answerable": float(np.mean(ans_max)) if ans_max else 0.0,
            "mean_max_prob_unanswerable": float(np.mean(unans_max)) if unans_max else 0.0,
            "top1_answerability_auroc": _binary_auroc(max_probs[name], answerable_flags),
        }
    return {
        "n_queries": n_queries,
        "n_docs": n_docs,
        "unanswerable_fraction": unanswerable_fraction,
        "negative_gaussian_weight_observed": saw_negative_gaussian_weight,
        "methods": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=str, default=None)
    args = parser.parse_args()
    result = run_multi_signal_benchmark()
    print(f"Negative Gaussian weight observed: {result['negative_gaussian_weight_observed']}")
    print(
        f"{'Method':<32} {'NDCG@10':>8} {'Skill':>8} {'CntRat':>8} "
        f"{'Slope':>8} {'n_eff':>6} {'AUROC':>6}"
    )
    for name, row in result["methods"].items():
        auroc = row["top1_answerability_auroc"]
        auroc_s = f"{auroc:6.3f}" if auroc is not None else "    --"
        print(
            f"{name:<32} {row['ndcg@10_answerable']:8.4f} {row['log_loss_skill']:+8.3f}"
            f" {row['count_ratio']:8.3f} {row['calibration_slope']:8.3f}"
            f" {row['mean_effective_signals']:6.2f} {auroc_s}"
        )
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="ascii")


if __name__ == "__main__":
    main()
