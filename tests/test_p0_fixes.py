#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Unit tests for P0 correctness and numerical-stability fixes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bayesian_bm25 import (
    BayesianProbabilityTransform,
    BlockMaxIndex,
    FusionDebugger,
    IsotonicCalibrator,
    TemporalBayesianTransform,
    VectorProbabilityTransform,
    calibrate_count,
    calibrate_query,
    ivf_density_prior,
)


def _prior_aware_bce_loss(
    transform: BayesianProbabilityTransform,
    scores: np.ndarray,
    labels: np.ndarray,
    tfs: np.ndarray,
    ratios: np.ndarray,
) -> float:
    """Exact mean binary cross-entropy of the prior-aware posterior."""
    lo = np.asarray(transform.score_to_log_odds(scores, tfs, ratios), dtype=np.float64)
    return float(np.mean(np.logaddexp(0.0, lo) - labels * lo))


class TestPriorAwareBCEAndNewton:
    def test_prior_aware_update_matches_exact_bce_gradient(self) -> None:
        """One prior_aware SGD step must move along the exact BCE gradient (not MSE)."""
        scores = np.array([0.8, 1.5, 2.4, 3.1, 4.5, 6.2], dtype=np.float64)
        labels = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0], dtype=np.float64)
        tfs = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
        ratios = np.array([1.3, 1.1, 0.9, 1.0, 0.7, 0.5], dtype=np.float64)

        alpha0, beta0 = 0.85, 2.1
        base_rate = 0.08
        eps = 1e-6

        t_ref = BayesianProbabilityTransform(alpha=alpha0, beta=beta0, base_rate=base_rate)
        t_pa = BayesianProbabilityTransform(alpha=alpha0 + eps, beta=beta0, base_rate=base_rate)
        t_ma = BayesianProbabilityTransform(alpha=alpha0 - eps, beta=beta0, base_rate=base_rate)
        t_pb = BayesianProbabilityTransform(alpha=alpha0, beta=beta0 + eps, base_rate=base_rate)
        t_mb = BayesianProbabilityTransform(alpha=alpha0, beta=beta0 - eps, base_rate=base_rate)

        grad_alpha_fd = (
            _prior_aware_bce_loss(t_pa, scores, labels, tfs, ratios)
            - _prior_aware_bce_loss(t_ma, scores, labels, tfs, ratios)
        ) / (2.0 * eps)
        grad_beta_fd = (
            _prior_aware_bce_loss(t_pb, scores, labels, tfs, ratios)
            - _prior_aware_bce_loss(t_mb, scores, labels, tfs, ratios)
        ) / (2.0 * eps)

        lr = 0.1
        decay_tau = 1000.0
        t_ref.update(
            scores, labels, learning_rate=lr, momentum=0.0, decay_tau=decay_tau,
            max_grad_norm=100.0, mode="prior_aware", tf=tfs, doc_len_ratio=ratios,
        )
        # First update uses effective_lr = lr / (1 + 1 / decay_tau).
        effective_lr = lr / (1.0 + 1.0 / decay_tau)
        step_alpha = (alpha0 - t_ref.alpha) / effective_lr
        step_beta = (beta0 - t_ref.beta) / effective_lr
        assert step_alpha == pytest.approx(grad_alpha_fd, rel=1e-6, abs=1e-7)
        assert step_beta == pytest.approx(grad_beta_fd, rel=1e-6, abs=1e-7)

    def test_prior_aware_fit_uses_prior_fn_and_base_rate(self) -> None:
        rng = np.random.default_rng(7)
        n = 400
        scores = rng.uniform(0.0, 8.0, size=n)
        tfs = rng.integers(1, 7, size=n).astype(np.float64)
        ratios = rng.uniform(0.4, 1.8, size=n)

        def custom_prior(
            _score: np.ndarray, tf: np.ndarray, ratio: np.ndarray,
        ) -> np.ndarray:
            return np.clip(0.2 + 0.08 * tf - 0.05 * ratio, 0.05, 0.95)

        true_alpha, true_beta, base_rate = 1.2, 4.0, 0.1
        oracle = BayesianProbabilityTransform(
            alpha=true_alpha, beta=true_beta, base_rate=base_rate, prior_fn=custom_prior,
        )
        probs = oracle.score_to_probability(scores, tfs, ratios)
        labels = (rng.random(n) < probs).astype(np.float64)

        gd = BayesianProbabilityTransform(
            alpha=0.5, beta=1.0, base_rate=base_rate, prior_fn=custom_prior,
        )
        gd.fit(
            scores, labels, learning_rate=0.2, max_iterations=2000, tolerance=1e-9,
            mode="prior_aware", tfs=tfs, doc_len_ratios=ratios,
        )
        newton = BayesianProbabilityTransform(
            alpha=0.5, beta=1.0, base_rate=base_rate, prior_fn=custom_prior,
        )
        newton.fit(
            scores, labels, method="newton",
            mode="prior_aware", tfs=tfs, doc_len_ratios=ratios,
        )

        # Both optimizers should reach the exact same stationary BCE optimum.
        assert newton.alpha == pytest.approx(gd.alpha, rel=1e-3, abs=1e-3)
        assert newton.beta == pytest.approx(gd.beta, rel=1e-3, abs=1e-3)
        loss_newton = _prior_aware_bce_loss(newton, scores, labels, tfs, ratios)
        loss_init = _prior_aware_bce_loss(
            BayesianProbabilityTransform(
                alpha=0.5, beta=1.0, base_rate=base_rate, prior_fn=custom_prior,
            ),
            scores, labels, tfs, ratios,
        )
        assert loss_newton < loss_init

    def test_newton_fit_balanced_matches_gd_on_large_scale_scores(self) -> None:
        rng = np.random.default_rng(11)
        scores = rng.normal(500.0, 100.0, size=300)
        true_lo = 0.02 * (scores - 520.0)
        labels = (rng.random(300) < 1.0 / (1.0 + np.exp(-true_lo))).astype(np.float64)

        t = BayesianProbabilityTransform(alpha=1.0, beta=0.0)
        t.fit(scores, labels, method="newton", mode="balanced")
        # Check first-order optimality conditions at the fitted parameters.
        p = 1.0 / (1.0 + np.exp(-(t.alpha * (scores - t.beta))))
        assert abs(float(np.mean((p - labels) * (scores - t.beta)))) < 1e-5
        assert abs(float(np.mean(-(p - labels) * t.alpha))) < 1e-5

    def test_temporal_transform_prior_fn_and_newton(self) -> None:
        rng = np.random.default_rng(19)
        n = 250
        scores = rng.uniform(0.0, 6.0, size=n)
        tfs = rng.uniform(1.0, 5.0, size=n)
        ratios = rng.uniform(0.5, 1.5, size=n)
        timestamps = np.arange(n, dtype=np.float64)

        def prior_fn(
            _score: np.ndarray, tf: np.ndarray, ratio: np.ndarray,
        ) -> np.ndarray:
            return np.clip(0.3 + 0.05 * tf - 0.05 * ratio, 0.1, 0.9)

        oracle = TemporalBayesianTransform(
            alpha=1.1, beta=3.0, decay_half_life=50.0, base_rate=0.15, prior_fn=prior_fn,
        )
        probs = oracle.score_to_probability(scores, tfs, ratios)
        labels = (rng.random(n) < probs).astype(np.float64)

        t_newton = TemporalBayesianTransform(
            alpha=0.5, beta=1.0, decay_half_life=50.0, base_rate=0.15, prior_fn=prior_fn,
        )
        t_newton.fit(
            scores, labels, timestamps=timestamps, method="newton",
            mode="prior_aware", tfs=tfs, doc_len_ratios=ratios,
        )
        t_gd = TemporalBayesianTransform(
            alpha=0.5, beta=1.0, decay_half_life=50.0, base_rate=0.15, prior_fn=prior_fn,
        )
        t_gd.fit(
            scores, labels, timestamps=timestamps, learning_rate=0.25, max_iterations=2500,
            tolerance=1e-9, mode="prior_aware", tfs=tfs, doc_len_ratios=ratios,
        )
        assert t_newton.alpha == pytest.approx(t_gd.alpha, rel=1e-3, abs=1e-3)
        assert t_newton.beta == pytest.approx(t_gd.beta, rel=1e-3, abs=1e-3)


class TestBlockMaxIndexSparseAndBounds:
    def test_build_sparse_matches_dense_build(self) -> None:
        rng = np.random.default_rng(3)
        dense = np.where(rng.random((6, 300)) < 0.15, rng.gamma(2.0, 1.5, size=(6, 300)), 0.0)
        indptr = [0]
        indices = []
        data = []
        for row in dense:
            nz = np.flatnonzero(row > 0.0)
            indices.extend(nz.tolist())
            data.extend(row[nz].tolist())
            indptr.append(len(indices))

        bmi_dense = BlockMaxIndex(block_size=32)
        bmi_dense.build(dense)
        bmi_sparse = BlockMaxIndex(block_size=32)
        bmi_sparse.build_sparse(
            np.array(indptr), np.array(indices), np.array(data), n_docs=300,
        )

        assert bmi_sparse.n_docs == 300
        assert bmi_sparse.n_terms == 6
        assert bmi_sparse.n_blocks == bmi_dense.n_blocks
        for t in range(6):
            for b in range(bmi_sparse.n_blocks):
                assert bmi_sparse.block_upper_bound(t, b) == pytest.approx(
                    bmi_dense.block_upper_bound(t, b),
                )

    def test_query_block_upper_bounds_hold_for_capped_query_calibration(self) -> None:
        rng = np.random.default_rng(13)
        dense = np.where(rng.random((4, 200)) < 0.25, rng.gamma(2.0, 8.0, size=(4, 200)), 0.0)
        bmi = BlockMaxIndex(block_size=25)
        bmi.build(dense)

        query_terms = [0, 2, 3]
        doc_scores = np.sum(dense[query_terms], axis=0)
        cal = calibrate_query(doc_scores, expected_relevant=1.5, ceiling=0.5)

        for b in range(bmi.n_blocks):
            start, end = b * 25, min((b + 1) * 25, 200)
            block_docs = doc_scores[start:end]
            ub_rank = bmi.query_block_upper_bound_ranking_score(query_terms, b, cal)
            ub_lo = bmi.query_block_upper_bound_log_odds(query_terms, b, cal)
            assert ub_rank >= float(np.max(cal.ranking_score(block_docs))) - 1e-12
            assert ub_lo >= float(np.max(cal.log_odds(block_docs))) - 1e-12

        # Extreme scores saturate log-odds at logit(ceiling) but ranking_score stays strict.
        huge = np.array([[60.0, 120.0]], dtype=np.float64)
        bmi_hi = BlockMaxIndex(block_size=1)
        bmi_hi.build(huge)
        r0 = bmi_hi.bayesian_block_upper_bound_ranking_score(0, 0, cal)
        r1 = bmi_hi.bayesian_block_upper_bound_ranking_score(0, 1, cal)
        assert r1 > r0


class TestVectorProbabilityAndDebuggerFixes:
    def test_gmm_log_space_handles_extreme_tail_distances(self) -> None:
        vpt = VectorProbabilityTransform(mu_G=0.8, sigma_G=0.01, base_rate=0.01)
        # 50 sigma away from background mean: linear exp(-0.5 * 50^2) underflows to 0.
        dists = np.array([0.20, 0.22, 0.25, 0.28, 0.30, 0.78, 0.80, 0.82], dtype=np.float64)
        f_r = vpt.estimate_gmm(dists)
        assert np.all(np.isfinite(f_r))
        assert np.all(f_r > 0.0)
        assert f_r[0] > f_r[-1]

    def test_kde_single_point_weights_do_not_collapse_bandwidth(self) -> None:
        rng = np.random.default_rng(9)
        bg = rng.normal(0.85, 0.12, size=500)
        vpt = VectorProbabilityTransform.fit_background(bg, base_rate=0.01)
        # Gap at index 1 puts weight 1 on a single point.
        dists = np.concatenate([[0.15], np.linspace(0.50, 0.75, 29)])
        w = np.zeros(30, dtype=np.float64)
        w[0] = 1.0
        lo = vpt.calibrate(dists, weights=w, method="kde", return_log_odds=True)
        assert np.all(np.isfinite(lo))
        assert float(np.min(lo)) > -1e4

    def test_ranking_score_breaks_marginal_saturation_ties(self) -> None:
        rng = np.random.default_rng(5)
        bg = rng.normal(0.85, 0.08, size=2000)
        vpt = VectorProbabilityTransform.fit_background(
            bg, base_rate=0.05, background_model="gaussian",
        )
        # Very close distances exceed the marginal posterior cap of 1.
        eval_d = np.array([0.05, 0.15, 0.30, 0.80], dtype=np.float64)
        sample_d = np.array([0.05, 0.10, 0.15, 0.20, 0.30, 0.75, 0.80, 0.85], dtype=np.float64)
        r_scores = vpt.ranking_score_with_sample(eval_d, sample_d, method="kde")
        assert np.all(np.isfinite(r_scores))
        assert r_scores[0] > r_scores[1] > r_scores[2] > r_scores[3]
        # Direct ranking_score() also stays finite and ordered.
        r_direct = vpt.ranking_score(sample_d, method="kde")
        assert np.all(np.isfinite(r_direct))
        assert r_direct[0] > r_direct[-1]

    def test_ivf_density_prior_validates_inputs(self) -> None:
        with pytest.raises(ValueError):
            ivf_density_prior(cell_population=-1.0, avg_population=10.0)
        with pytest.raises(ValueError):
            ivf_density_prior(cell_population=10.0, avg_population=0.0)
        with pytest.raises(ValueError):
            ivf_density_prior(cell_population=10.0, avg_population=10.0, gamma=0.0)

    def test_debugger_calibrated_vector_and_evidence_document(self) -> None:
        rng = np.random.default_rng(17)
        bg = rng.normal(0.75, 0.10, size=1000)
        vpt = VectorProbabilityTransform.fit_background(bg, base_rate=0.02)
        assert vpt.background_model == "kde"

        transform = BayesianProbabilityTransform(alpha=1.0, beta=2.0, base_rate=0.02)
        dbg = FusionDebugger(transform)

        v_trace = dbg.trace_calibrated_vector(
            0.25, 0.65, calibrator=vpt, f_R=2.5, calibration_method="kde",
        )
        assert v_trace.background_model == "kde"
        assert v_trace.background_kind == "marginal"
        assert v_trace.f_G is not None and v_trace.f_G > 0.0
        assert v_trace.evidence is not None and math.isfinite(v_trace.evidence)

        lex_scores = np.array([8.0, 5.0, 2.0, 0.0, 0.0, 0.0])
        den_scores = np.array([0.85, 0.60, 0.40, 0.25, 0.15, 0.05])
        lex_cal = calibrate_query(lex_scores, expected_relevant=1.0, ceiling=0.6)
        den_cal = calibrate_query(den_scores, expected_relevant=1.0)
        post_cal = calibrate_count(
            lex_cal.evidence(lex_scores) + den_cal.evidence(den_scores),
            expected_relevant=1.0,
            ceiling=0.6,
        )
        doc_trace = dbg.trace_evidence_document(
            lexical_calibration=lex_cal,
            bm25_score=8.0,
            dense_calibration=den_cal,
            dense_similarity=0.85,
            post_fusion_calibration=post_cal,
            doc_id="doc-1",
        )
        rendered = dbg.format_trace(doc_trace)
        assert "ceiling" in rendered
        assert "ranking_score" in rendered
        assert "posterior_log_odds" in rendered


class TestIsotonicCalibratorFixes:
    def test_tie_order_invariance_sample_weight_and_log_odds(self) -> None:
        scores = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0], dtype=np.float64)
        labels = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0], dtype=np.float64)

        iso1 = IsotonicCalibrator()
        iso1.fit(scores, labels)

        # Permute order of identical scores; fit must be identical.
        perm = np.array([1, 2, 0, 4, 3, 6, 5])
        iso2 = IsotonicCalibrator()
        iso2.fit(scores[perm], labels[perm])

        probe = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
        np.testing.assert_allclose(iso1.calibrate(probe), iso2.calibrate(probe), atol=1e-12)

        lo = iso1.log_odds(probe)
        assert lo.shape == probe.shape
        assert np.all(np.isfinite(lo))
        assert np.all(np.diff(lo) >= -1e-12)

        # Sample weights: weighting the positive at score=1 heavily raises its estimate.
        w = np.array([1.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        iso_w = IsotonicCalibrator()
        iso_w.fit(scores, labels, sample_weight=w)
        assert float(iso_w.calibrate(1.0)) > float(iso1.calibrate(1.0))
