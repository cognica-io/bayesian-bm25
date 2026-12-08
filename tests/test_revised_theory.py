#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Tests for theoretical refinements in the condensed From Scores to Evidence paper."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bayesian_bm25 import (
    ConstantQueryPriorProvider,
    HybridEvidencePipeline,
    MultiFieldScorer,
    PrevalenceQueryPriorProvider,
    QueryPrior,
    apply_answerability_gate,
    calibrate_count,
    calibrate_query,
    ivf_query_background_moments,
    occupation_variance,
    offset_sensitivity,
    solve_offset,
)
from benchmarks.simple_ivf import SimpleIVF


class TestImplicitSensitivityRemark26:
    @pytest.mark.parametrize("ceiling", [1.0, 0.6])
    @pytest.mark.parametrize("weighted", [False, True])
    def test_exact_implicit_derivatives_match_finite_differences(
        self, ceiling: float, weighted: bool,
    ) -> None:
        rng = np.random.default_rng(42)
        logits = rng.normal(0.0, 2.2, size=80)
        weights = rng.uniform(0.5, 4.0, size=80) if weighted else None
        r = 3.5
        eps = 1e-6

        cal = calibrate_count(logits, r, ceiling=ceiling, weights=weights)
        assert cal.occupation_variance is not None
        assert cal.occupation_variance == pytest.approx(
            occupation_variance(logits, cal.offset, weights=weights), rel=1e-10,
        )

        cal_hi = calibrate_count(logits, r + eps, ceiling=ceiling, weights=weights)
        cal_lo = calibrate_count(logits, r - eps, ceiling=ceiling, weights=weights)
        fd_dc_dr = (cal_hi.offset - cal_lo.offset) / (2.0 * eps)
        fd_dc_dlogr = r * fd_dc_dr

        assert cal.d_offset_d_count() == pytest.approx(fd_dc_dr, rel=1e-6)
        assert cal.d_offset_d_log_count() == pytest.approx(fd_dc_dlogr, rel=1e-6)

        # Also check through QueryCalibration.
        scores = np.exp(0.3 * logits)
        qcal = calibrate_query(scores, expected_relevant=r, ceiling=ceiling, weights=weights)
        qcal_hi = calibrate_query(
            scores, expected_relevant=r + eps, ceiling=ceiling, weights=weights,
        )
        qcal_lo = calibrate_query(
            scores, expected_relevant=r - eps, ceiling=ceiling, weights=weights,
        )
        q_fd = (qcal_hi.offset - qcal_lo.offset) / (2.0 * eps)
        assert qcal.d_offset_d_count() == pytest.approx(q_fd, rel=1e-6)
        assert qcal.d_offset_d_log_count() == pytest.approx(r * q_fd, rel=1e-6)

    def test_dilute_scale_invariance_and_degenerate_variance_floor(self) -> None:
        # Dilute regime: dc / d(log R) ~ -1 across orders of magnitude of R.
        rng = np.random.default_rng(7)
        logits = rng.normal(0.0, 1.0, size=5000)
        for r in (0.05, 0.5, 2.0):
            cal = calibrate_count(logits, r)
            assert cal.d_offset_d_log_count() == pytest.approx(-1.0, abs=0.05)

        # Sharp gap separating 1 doc at logit 50 from 999 docs at logit 0 with R / omega = 1.0:
        # V_q -> 0+, so raw derivative diverges, while variance_floor_ratio caps |dc/d log R|.
        sharp = np.zeros(1000, dtype=np.float64)
        sharp[0] = 50.0
        cal_sharp = calibrate_count(sharp, 0.8, ceiling=0.8)
        assert abs(cal_sharp.d_offset_d_log_count()) > 1e6
        capped = cal_sharp.d_offset_d_log_count(variance_floor_ratio=0.05)
        assert capped == pytest.approx(-20.0, rel=1e-9)

        # Zero variance with zero floor returns -inf cleanly.
        dc_dr, dc_dlogr = offset_sensitivity(0.0, 1.0, ceiling=1.0, variance_floor_ratio=0.0)
        assert dc_dr == -math.inf and dc_dlogr == -math.inf

    def test_constant_score_return_variance(self) -> None:
        offset, var = solve_offset(np.full(100, 3.0), 10.0, return_variance=True)
        assert math.isfinite(offset)
        assert var == pytest.approx(10.0 * (1.0 - 0.1), rel=1e-12)


class TestIntensiveVsExtensiveQueryPrior:
    def test_prevalence_rescales_with_population_while_count_stays_fixed(self) -> None:
        fixed = ConstantQueryPriorProvider(
            QueryPrior.from_count(1.0, ceiling=0.7, kappa=1.2)
        )
        prev = PrevalenceQueryPriorProvider(0.004, ceiling=0.7, kappa=1.2)

        for n_pop, expected_prev_count in ((1000.0, 4.0), (250.0, 1.0)):
            p_fixed = fixed.prior_for_query("q", population_size=n_pop)
            p_prev = prev.prior_for_query("q", population_size=n_pop)
            assert p_fixed.expected_relevant == pytest.approx(1.0)
            assert p_prev.expected_relevant == pytest.approx(expected_prev_count)
            # Intensive constants remain invariant across subsampled populations.
            assert p_prev.ceiling == pytest.approx(0.7)
            assert p_prev.kappa == pytest.approx(1.2)

        # End-to-end HybridEvidencePipeline rescales posterior mass on filtered scan.
        rng = np.random.default_rng(11)
        bm25 = np.where(rng.random(1000) < 0.25, rng.gamma(2.0, 2.0, size=1000), 0.0)
        dense = rng.normal(0.2, 0.12, size=1000)
        pipe = HybridEvidencePipeline(prior_provider=prev, dense_unit="tail", tail_depth=50)
        res_full, _, _ = pipe.fuse_lexical_dense(bm25, dense, query="q")
        res_quarter, _, _ = pipe.fuse_lexical_dense(bm25[:250], dense[:250], query="q")
        assert float(np.sum(res_full.probabilities)) == pytest.approx(4.0, rel=1e-5)
        assert float(np.sum(res_quarter.probabilities)) == pytest.approx(1.0, rel=1e-5)

    def test_query_prior_validation(self) -> None:
        with pytest.raises(ValueError):
            QueryPrior()  # neither count nor prevalence
        with pytest.raises(ValueError):
            QueryPrior(expected_relevant=1.0, prevalence=0.01)  # both
        with pytest.raises(ValueError):
            QueryPrior.from_prevalence(0.8, ceiling=0.6)  # prevalence >= ceiling


class TestPreFusionElitenessCeilingRemark215:
    def test_pre_fusion_ceiling_prevents_single_channel_outlier_domination(self) -> None:
        rng = np.random.default_rng(19)
        n = 1000
        bm25 = np.where(rng.random(n) < 0.30, rng.gamma(2.0, 1.2, size=n), 0.0)
        dense = rng.normal(0.20, 0.08, size=n)

        # Doc 0: extreme lexical outlier, mediocre dense match.
        bm25[0] = 120.0
        dense[0] = 0.25
        # Doc 1: strong lexical match AND top dense match.
        bm25[1] = 14.0
        dense[1] = 0.65

        uncapped = HybridEvidencePipeline(
            expected_relevant=2.0, fusion="additive", dense_unit="tail", tail_depth=50,
        )
        res_uncapped, _, _ = uncapped.fuse_lexical_dense(bm25, dense)
        # Uncapped lexical outlier overwhelms dense and ranks Doc 0 above Doc 1.
        assert res_uncapped.ranking_scores[0] > res_uncapped.ranking_scores[1]

        eliteness = HybridEvidencePipeline(
            expected_relevant=2.0,
            lexical_ceiling=0.7,
            dense_ceiling=0.7,
            ceiling=0.6,
            fusion="additive",
            dense_unit="tail",
            tail_depth=50,
        )
        res_elite, lex_cal, den_cal = eliteness.fuse_lexical_dense(bm25, dense)
        assert lex_cal.ceiling == pytest.approx(0.7)
        assert den_cal.ceiling == pytest.approx(0.7)
        # Pre-fusion eliteness saturates Doc 0's lexical LLR so two-channel Doc 1 wins.
        assert res_elite.ranking_scores[1] > res_elite.ranking_scores[0]
        assert float(np.max(res_elite.probabilities)) <= 0.6 + 1e-9

    def test_multi_field_scorer_pre_fusion_field_ceilings(self) -> None:
        docs = [
            {"title": ["alpha", "alpha", "alpha", "alpha"], "body": ["unrelated", "noise"]},
            {"title": ["alpha"], "body": ["alpha", "beta", "gamma"]},
            {"title": ["other"], "body": ["beta", "delta"]},
            {"title": ["misc"], "body": ["delta", "epsilon"]},
            {"title": ["zeta"], "body": ["eta", "theta"]},
        ]
        scorer = MultiFieldScorer(
            fields=["title", "body"],
            calibration="query",
            expected_relevant=1.0,
            ceiling=0.5,
            field_ceilings={"title": 0.6, "body": 0.8},
        )
        scorer.index(docs, show_progress=False)
        probs = scorer.get_probabilities(["alpha", "beta"])
        assert float(np.sum(probs)) == pytest.approx(1.0, rel=1e-5)
        assert float(np.max(probs)) <= 0.5 + 1e-9


class TestMassSharingInversionRemark27:
    def test_fixed_count_inverts_top1_between_answerable_and_unanswerable_queries(self) -> None:
        # Answerable query: 1 relevant doc + 1 high-scoring near-miss distractor.
        ans_logits = np.zeros(200, dtype=np.float64)
        ans_logits[0] = 12.0
        ans_logits[1] = 11.9
        cal_ans = calibrate_count(ans_logits, expected_relevant=1.0)
        max_p_ans = float(np.max(cal_ans.probability(ans_logits)))

        # Unanswerable query: 1 lone near-miss distractor absorbs almost the full unit mass.
        unans_logits = np.zeros(200, dtype=np.float64)
        unans_logits[0] = 11.9
        cal_unans = calibrate_count(unans_logits, expected_relevant=1.0)
        max_p_unans = float(np.max(cal_unans.probability(unans_logits)))

        # Strict mass-sharing inversion under fixed R_q = 1 (Remark 2.7).
        assert max_p_unans > max_p_ans + 0.4

        # External answerability gate resolves the inversion.
        gated_ans = float(
            np.max(apply_answerability_gate(cal_ans.log_odds(ans_logits), 0.95, from_log_odds=True))
        )
        gated_unans = float(
            np.max(
                apply_answerability_gate(cal_unans.log_odds(unans_logits), 0.05, from_log_odds=True)
            )
        )
        assert gated_ans > gated_unans


class TestIVFProposition34RecenteringAndCrossTerm:
    def test_recenter_centroids_exact_first_moment_and_cross_term_formula(self) -> None:
        rng = np.random.default_rng(31)
        n_docs, dim, n_cells = 240, 24, 6
        centers = rng.normal(size=(n_cells, dim)).astype(np.float32)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        assign = rng.integers(0, n_cells, size=n_docs)
        emb = centers[assign] + 0.35 * rng.normal(size=(n_docs, dim)).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)

        # Build with only 1 k-means iter + recenter_centroids=True so centroids are exact
        # normalized means of their final members (Proposition 3.4 hypothesis).
        ivf = SimpleIVF.build(
            emb, n_cells=n_cells, max_iterations=1, seed=31, recenter_centroids=True,
        )
        q = rng.normal(size=dim).astype(np.float32)
        q /= np.linalg.norm(q)

        # Exact first-moment identity per cell: sum_{x in c} <q, x> = s_c * A_c.
        c_scores = (ivf.centroids.astype(np.float64) @ q.astype(np.float64))
        all_sims = (ivf.embeddings.astype(np.float64) @ q.astype(np.float64))
        for cid in range(n_cells):
            mask = ivf.assignments == cid
            if np.any(mask):
                assert float(np.sum(all_sims[mask])) == pytest.approx(
                    float(c_scores[cid] * ivf.cell_cosine_sums[cid]), abs=1e-4,
                )

        # Verify query_background with use_cross_term=True runs and matches exact mean closely.
        res = ivf.search(q, k=20, nprobe=2)
        mu_with, sd_with = ivf.query_background(res, query_vector=q, use_cross_term=True)
        exact_mean = float(np.mean(1.0 - all_sims))
        exact_std = float(np.std(1.0 - all_sims))
        assert mu_with == pytest.approx(exact_mean, abs=1e-4)
        assert abs(sd_with - exact_std) < 0.05

        # Direct ivf_query_background_moments cross-term validation error check.
        with pytest.raises(ValueError, match="cell_cross_dots"):
            ivf_query_background_moments(
                c_scores,
                ivf.cell_populations,
                ivf.cell_cosine_sums,
                ivf.cell_cosine_square_sums,
                res.probed_cell_ids,
                res.candidate_scores,
                res.candidate_cell_ids,
                1.0 - ivf.background_distances[res.candidate_indices],
                cell_cross_dots=np.zeros(n_cells + 1),
            )
