#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Unit tests for judgment-based calibration and pure-NumPy LogisticPopulation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bayesian_bm25 import (
    DEFAULT_CEILING_GRID,
    DEFAULT_SLOPE_GRID,
    LogisticPopulation,
    estimate_ceiling_from_judgments,
    fit_ceiling_and_slope,
    fit_standardized_slopes,
    select_judgment_strata,
    solve_offset,
)
from bayesian_bm25.count_calibration import ceiling_log_odds
from bayesian_bm25.probability import sigmoid


class TestLogisticPopulationPureNumPy:
    def test_quadrature_matches_exact_solve_offset(self) -> None:
        rng = np.random.default_rng(42)
        ev = rng.normal(0.0, 1.8, size=1000)
        pop = LogisticPopulation(ev, max_slope=3.0)
        for slope in (0.5, 1.0, 2.0):
            for count in (0.5, 2.0, 15.0):
                c_quad = pop.solve(slope, count)
                c_exact = solve_offset(slope * ev, count)
                assert c_quad == pytest.approx(c_exact, abs=1e-6)


class TestJudgmentStrataAndCeiling:
    def test_select_judgment_strata_without_replacement_and_fallback(self) -> None:
        probs = np.concatenate([
            np.linspace(0.91, 0.99, 50),
            np.linspace(0.35, 0.85, 12),  # fewer than per_stratum=30
            np.linspace(0.05, 0.25, 45),
            np.full(20, 0.001),
        ])
        out = select_judgment_strata(probs, per_stratum=30, seed=7)
        assert out["available_counts"] == (50, 12, 45)
        assert out["sampled_counts"] == (30, 12, 30)
        assert out["sure"].size == 30
        assert out["stratified"].size == 72
        assert np.unique(out["stratified"]).size == 72
        assert np.all(probs[out["sure"]] >= 0.9)

    def test_estimate_ceiling_exact_fraction_and_unavailable_cases(self) -> None:
        probs = np.array([0.95, 0.92, 0.91, 0.98, 0.40, 0.20])
        labels = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
        res = estimate_ceiling_from_judgments(labels, probabilities=probs, sure_threshold=0.9)
        assert res.available is True
        assert res.n_judgments == 4
        assert res.n_relevant == 3
        assert res.ceiling == pytest.approx(0.75)
        assert res.standard_error == pytest.approx(1.0 / (2.0 * math.sqrt(4)))

        # sure_mask mode gives identical result.
        res_mask = estimate_ceiling_from_judgments(labels, sure_mask=probs >= 0.9)
        assert res_mask.ceiling == pytest.approx(0.75)

        # No sure documents -> unavailable.
        res_empty = estimate_ceiling_from_judgments(
            labels, probabilities=np.full_like(probs, 0.2), sure_threshold=0.9,
        )
        assert res_empty.available is False
        assert res_empty.ceiling is None
        assert res_empty.reason == "no_sure_documents"

        # Zero relevant among sure documents -> unavailable (no pseudocount).
        res_zero = estimate_ceiling_from_judgments(
            np.zeros_like(labels), probabilities=probs, sure_threshold=0.9,
        )
        assert res_zero.available is False
        assert res_zero.ceiling == 0.0
        assert res_zero.reason == "zero_empirical_ceiling"


class TestFitCeilingAndSlope:
    def test_recovers_known_ceiling_and_slope(self) -> None:
        rng = np.random.default_rng(123)
        true_ceiling = 0.5
        true_slope = 2.0
        n_queries = 40
        n_docs = 250
        r_q = 3.0

        populations = []
        for _ in range(n_queries):
            ev = rng.normal(0.0, 1.0, size=n_docs)
            # Include clear high-evidence head candidates so ceiling < 1 is identifiable.
            ev[:5] = rng.uniform(5.0, 7.0, size=5)
            populations.append(ev)
        q_idx_list = []
        d_idx_list = []
        y_list = []
        for qi, ev in enumerate(populations):
            c = solve_offset(true_slope * ev, r_q / true_ceiling)
            lo = ceiling_log_odds(true_slope * ev - c, true_ceiling)
            p = sigmoid(lo)
            y_all = (rng.random(n_docs) < p).astype(np.float64)
            # Judge top 30 docs per query so head ceiling and slope are well-identified.
            top_docs = np.argsort(-ev)[:30]
            q_idx_list.append(np.full(top_docs.size, qi, dtype=np.int64))
            d_idx_list.append(top_docs)
            y_list.append(y_all[top_docs])

        q_idx = np.concatenate(q_idx_list)
        d_idx = np.concatenate(d_idx_list)
        labels = np.concatenate(y_list)

        res_quad = fit_ceiling_and_slope(
            populations, q_idx, d_idx, labels, r_q,
            ceilings=DEFAULT_CEILING_GRID, slopes=DEFAULT_SLOPE_GRID,
            mode="both", use_quadrature=True,
        )
        res_exact = fit_ceiling_and_slope(
            populations, q_idx, d_idx, labels, r_q,
            ceilings=DEFAULT_CEILING_GRID, slopes=DEFAULT_SLOPE_GRID,
            mode="both", use_quadrature=False,
        )
        assert res_quad.available is True
        assert res_quad.ceiling == res_exact.ceiling
        assert res_quad.slope == res_exact.slope
        assert abs(res_quad.ceiling - true_ceiling) <= 0.15
        assert 1.1 <= res_quad.slope <= 3.0

        # mode="ceiling" fixes slope=1; mode="slope" fixes ceiling=1.
        res_c = fit_ceiling_and_slope(populations, q_idx, d_idx, labels, r_q, mode="ceiling")
        res_s = fit_ceiling_and_slope(populations, q_idx, d_idx, labels, r_q, mode="slope")
        assert res_c.slope == 1.0
        assert res_s.ceiling == 1.0

    def test_infeasible_grid_returns_unavailable(self) -> None:
        populations = [np.linspace(0.0, 1.0, 10)]
        res = fit_ceiling_and_slope(
            populations,
            np.array([0, 0]),
            np.array([0, 1]),
            np.array([1.0, 0.0]),
            expected_relevant=8.0,
            ceilings=[0.1, 0.2, 0.5],  # R / omega >= 16 > 10 for all candidates
        )
        assert res.available is False
        assert res.reason == "infeasible_count_for_grid"


class TestFitStandardizedSlopes:
    def test_recovers_multi_signal_slopes_and_hits_zero_profile_gradient(self) -> None:
        rng = np.random.default_rng(99)
        true_kappa = np.array([1.4, 2.6], dtype=np.float64)
        features = []
        labels = []
        for _ in range(35):
            x = rng.normal(0.0, 1.0, size=(120, 2))
            g = x @ true_kappa
            c = solve_offset(g, 4.0)
            p = sigmoid(g - c)
            y = (rng.random(120) < p).astype(np.float64)
            features.append(x)
            labels.append(y)

        fitted = fit_standardized_slopes(features, labels)
        assert fitted.shape == (2,)
        assert np.allclose(fitted, true_kappa, rtol=0.25)

        # Verify first-order profile-likelihood stationarity at the fitted kappa.
        grad = np.zeros(2, dtype=np.float64)
        for x, y in zip(features, labels, strict=True):
            obs = float(np.sum(y))
            if 0.0 < obs < y.size:
                g = x @ fitted
                c = solve_offset(g, obs)
                p = sigmoid(g - c)
                grad += (p - y) @ x
        assert float(np.max(np.abs(grad))) < 1e-4

    def test_single_signal_1d_features_supported(self) -> None:
        rng = np.random.default_rng(7)
        features = []
        labels = []
        for _ in range(25):
            x = rng.normal(0.0, 1.0, size=100)
            c = solve_offset(1.8 * x, 3.0)
            y = (rng.random(100) < sigmoid(1.8 * x - c)).astype(np.float64)
            features.append(x)
            labels.append(y)

        fitted = fit_standardized_slopes(features, labels)
        assert fitted.shape == (1,)
        assert 1.0 < fitted[0] < 3.0
