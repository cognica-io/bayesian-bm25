#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Scenario: 3-signal hybrid fusion, 30-judgment ceiling, and answerability gate.

Demonstrates the end-to-end "From Scores to Evidence" workflow:
1. Calibrate lexical BM25 scores (retaining non-match evidence at s=0),
   dense cosine similarities in tail units (Section 3.5), and a Platt-
   calibrated neural reranker (Section 2.4);
2. Fuse all three signals with correlation-aware scaling (Theorem 4.2,
   Section 4.3) via ``HybridEvidencePipeline``;
3. Estimate the relevance ceiling from 30 judged sure documents
   (Remark 2.15, Section 5.4) without changing the document ranking;
4. Gate predictions by application-supplied query answerability
   (Remark 2.7, Section 6.2) so unanswerable queries cleanly receive zero
   relevance mass.

Run from the repository root: python -m examples.multi_signal_hybrid
"""

import numpy as np

from bayesian_bm25 import (
    CalibrationContext,
    HybridEvidencePipeline,
    PlattCalibrator,
    QueryPrior,
    apply_answerability_gate,
    calibration_report_from_log_odds,
    estimate_ceiling_from_judgments,
    select_judgment_strata,
)


def main() -> None:
    rng = np.random.default_rng(7)
    n_docs = 500
    n_train_queries = 40
    true_ceiling = 0.55

    # 1. Fit a Platt calibrator for an external neural reranker.
    cal_scores = rng.normal(0.0, 1.0, size=1000)
    cal_labels = (rng.random(1000) < 1.0 / (1.0 + np.exp(-(2.0 * cal_scores - 3.0)))).astype(float)
    reranker = PlattCalibrator()
    reranker.fit(cal_scores, cal_labels)
    reranker_prior = float(np.log(np.mean(cal_labels) / (1.0 - np.mean(cal_labels))))

    # 2. Baseline pipeline (ceiling=1.0 convention) over 3 correlated signals.
    base_pipeline = HybridEvidencePipeline(
        expected_relevant=2.0,
        ceiling=1.0,
        fusion="pooled",
        alpha="correlation",
        post_fusion_consistency=True,
        dense_unit="tail",
        tail_depth=50,
    )

    # Simulate training queries with clear head candidates so sure documents exist.
    all_probs = []
    all_labels = []
    for _ in range(n_train_queries):
        latent = rng.normal(0.0, 1.0, size=n_docs)
        latent[:3] = rng.uniform(4.5, 6.0, size=3)
        bm25 = np.where(
            (latent > 2.0) | (rng.random(n_docs) < 0.30),
            np.maximum(0.0, 3.0 + 3.0 * latent + rng.normal(0.0, 0.5, n_docs)),
            0.0,
        )
        dense = np.clip(0.30 + 0.14 * latent + rng.normal(0.0, 0.06, n_docs), -1.0, 1.0)
        rerank_raw = 1.6 * latent + rng.normal(0.0, 0.5, n_docs)
        standout = 1.0 / (1.0 + np.exp(-(2.5 * latent - 6.0)))
        y = (rng.random(n_docs) < true_ceiling * standout).astype(np.float64)

        res, _, _ = base_pipeline.fuse_lexical_dense(
            bm25,
            dense,
            extra_signals={"reranker": np.asarray(reranker.log_odds(rerank_raw))},
            extra_source_priors={"reranker": reranker_prior},
        )
        all_probs.append(res.probabilities)
        all_labels.append(y)

    # 3. Estimate the relevance ceiling from 30 judged sure documents (Remark 2.15).
    flat_p = np.concatenate(all_probs)
    flat_y = np.concatenate(all_labels)
    strata = select_judgment_strata(flat_p, per_stratum=30, seed=42)
    sure_idx = strata["sure"]
    ceiling_fit = estimate_ceiling_from_judgments(flat_y[sure_idx])
    est_ceiling = ceiling_fit.ceiling if ceiling_fit.available and ceiling_fit.ceiling else 1.0
    if ceiling_fit.available and ceiling_fit.ceiling is not None:
        print(
            f"30-judgment sure ceiling: omega={ceiling_fit.ceiling:.3f} "
            f"(n={ceiling_fit.n_judgments}, SE<={ceiling_fit.standard_error:.3f}, "
            f"true={true_ceiling:.2f})"
        )
    else:
        print(f"Sure-document ceiling unavailable: {ceiling_fit.reason}")

    # 4. Apply the estimated ceiling to a held-out query without changing rank order.
    latent = rng.normal(0.0, 1.0, size=n_docs)
    latent[:3] = rng.uniform(4.5, 6.0, size=3)
    bm25 = np.where(
        (latent > 2.0) | (rng.random(n_docs) < 0.30),
        np.maximum(0.0, 3.0 + 3.0 * latent + rng.normal(0.0, 0.5, n_docs)),
        0.0,
    )
    dense = np.clip(0.30 + 0.14 * latent + rng.normal(0.0, 0.06, n_docs), -1.0, 1.0)
    rerank_raw = 1.6 * latent + rng.normal(0.0, 0.5, n_docs)
    standout = 1.0 / (1.0 + np.exp(-(2.5 * latent - 6.0)))
    y_test = (rng.random(n_docs) < true_ceiling * standout).astype(np.float64)

    base_res, _, _ = base_pipeline.fuse_lexical_dense(
        bm25,
        dense,
        extra_signals={"reranker": np.asarray(reranker.log_odds(rerank_raw))},
        extra_source_priors={"reranker": reranker_prior},
    )
    capped_pipeline = HybridEvidencePipeline(
        expected_relevant=2.0,
        ceiling=est_ceiling,
        fusion="pooled",
        alpha="correlation",
        post_fusion_consistency=True,
        dense_unit="tail",
        tail_depth=50,
    )
    capped_res, _, _ = capped_pipeline.fuse_lexical_dense(
        bm25,
        dense,
        extra_signals={"reranker": np.asarray(reranker.log_odds(rerank_raw))},
        extra_source_priors={"reranker": reranker_prior},
    )

    # Verify rank invariance (Proposition 2.13) and count conservation (Corollary 2.12).
    assert np.array_equal(
        np.argsort(-base_res.ranking_scores, kind="stable")[:10],
        np.argsort(-capped_res.ranking_scores, kind="stable")[:10],
    )
    np.testing.assert_allclose(capped_res.probabilities.sum(), 2.0, rtol=1e-9)
    print(
        f"Held-out query: effective_signals={capped_res.effective_signals:.2f}, "
        f"top-1 prob {base_res.probabilities.max():.3f} -> {capped_res.probabilities.max():.3f}"
    )

    # 5. Application-layer answerability gating for an uncertain or unanswerable query.
    qp = QueryPrior(expected_relevant=2.0, answerable_probability=0.25, ceiling=est_ceiling)
    gated_probs = apply_answerability_gate(
        capped_res.posterior_log_odds, qp.answerable_probability, from_log_odds=True,
    )
    print(
        f"After answerability gate (P(answerable)={qp.answerable_probability:.2f}): "
        f"unconditional expected count={gated_probs.sum():.3f}"
    )

    ctx = CalibrationContext(
        reference_population="corpus",
        count_source="supplied",
        slope_source="convention",
        ceiling_source="sure_judgments",
    )
    report = calibration_report_from_log_odds(capped_res.posterior_log_odds, y_test, context=ctx)
    print(
        f"Corpus diagnostic: skill={report.log_loss_skill:+.3f}, "
        f"count_ratio={report.count_ratio:.2f}"
    )


if __name__ == "__main__":
    main()
