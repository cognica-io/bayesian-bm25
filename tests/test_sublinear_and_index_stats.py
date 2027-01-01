#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Tests for sub-linear lexical calibration, BMW pruning, ANN index stats, and text identity."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bayesian_bm25 import (
    BayesianBM25Scorer,
    TermIndexStatistics,
    calibrate_query,
    calibrate_query_from_tail_sample,
    deduplicate_corpus,
    exclude_query_copies,
    find_near_duplicates,
    hnsw_edge_background_moments,
    hnsw_local_density_prior,
    hnsw_trajectory_density_sample,
    ivf_query_background_moments,
    merge_alias_judgments,
)


def _make_synthetic_corpus(
    n_docs: int = 300, vocab_size: int = 120, seed: int = 42,
) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
    p = 1.0 / (ranks**1.1)
    p /= p.sum()
    vocab = [f"w{i}" for i in range(vocab_size)]
    return [
        [vocab[i] for i in rng.choice(vocab_size, size=int(rng.integers(8, 25)), p=p)]
        for _ in range(n_docs)
    ]


class TestTailSampleAndFactorizedCalibration:
    def test_tail_sample_degenerates_to_exact_when_all_scores_observed(self) -> None:
        rng = np.random.default_rng(5)
        scores = np.where(rng.random(400) < 0.3, rng.gamma(2.0, 2.0, size=400), 0.0)
        exact = calibrate_query(scores, expected_relevant=2.5, ceiling=0.8)
        top_all = calibrate_query_from_tail_sample(
            scores, np.empty(0), population_size=400, expected_relevant=2.5, ceiling=0.8,
            scale=exact.scale,
        )
        assert top_all.offset == pytest.approx(exact.offset, abs=1e-9)

        # Partial top-k + tail sample preserves count and tracks exact offset closely.
        order = np.argsort(-scores)
        top_k = scores[order[:40]]
        rem = scores[order[40:]]
        sample = rng.choice(rem, size=200, replace=False)
        approx = calibrate_query_from_tail_sample(
            top_k, sample, population_size=400, expected_relevant=2.5, ceiling=0.8,
            scale=exact.scale,
        )
        assert abs(approx.offset - exact.offset) < 0.15

    def test_term_index_statistics_exact_single_term_moments_and_cgf(self) -> None:
        # 2 terms across 10 docs.
        indptr = np.array([0, 4, 7], dtype=np.int64)
        data = np.array([1.0, 2.0, 3.0, 4.0, 2.0, 2.0, 5.0], dtype=np.float64)
        stats = TermIndexStatistics.build_from_csr(indptr, data, n_docs=10, n_bins=8)

        # Single term 0: 4 postings [1, 2, 3, 4], exact matching mean=2.5, std=sqrt(1.25).
        sigma, mean_m, frac = stats.query_moments([0])
        assert mean_m == pytest.approx(2.5)
        assert sigma == pytest.approx(math.sqrt(1.25))
        assert frac == pytest.approx(0.4)

        # Single term with <= n_bins postings gives exact CGF.
        slope = 0.7
        expected_cgf = math.log(0.6 + 0.4 * float(np.mean(np.exp(slope * data[:4]))))
        assert stats.factorized_cgf([0], slope) == pytest.approx(expected_cgf, rel=1e-10)

        cal = stats.factorized_calibration([0, 1], expected_relevant=1.0, ceiling=0.8)
        assert cal.slope > 0.0
        assert math.isfinite(cal.offset)
        assert cal.ceiling == 0.8


class TestScorerSubLinearAndPrunedRetrieval:
    @pytest.mark.parametrize("k", [4, 9, 32])
    def test_sparse_hits_fill_from_lowest_unmatched_ids(self, k: int) -> None:
        # Tied hits straddle the prefix used for zero-score padding.
        corpus = [["needle"] if i in (0, 2, 17) else ["other"] for i in range(32)]
        scorer = BayesianBM25Scorer(calibration="query", intercept_method="factorized")
        scorer.index(corpus, show_progress=False)
        expected_docs, expected_probs = scorer.retrieve([["needle"]], k=k, show_progress=False)
        docs, probs, _ = scorer.retrieve_pruned(["needle"], k=k, block_size=4)

        expected_order = [0, 2, 17] + [i for i in range(32) if i not in (0, 2, 17)]
        np.testing.assert_array_equal(docs, expected_order[:k])
        np.testing.assert_array_equal(docs, expected_docs[0])
        np.testing.assert_allclose(probs, expected_probs[0], rtol=1e-12)

    def test_intercept_methods_and_exact_bmw_pruned_retrieval(self) -> None:
        corpus = _make_synthetic_corpus(n_docs=400, vocab_size=180, seed=11)
        exact_scorer = BayesianBM25Scorer(
            calibration="query", intercept_method="exact", expected_relevant=2.0,
        )
        exact_scorer.index(corpus, show_progress=False)

        for method in ("dilute", "tail_sample", "factorized"):
            sc = BayesianBM25Scorer(
                calibration="query", intercept_method=method, expected_relevant=2.0,
                tail_sample_size=128,
            )
            sc.index(corpus, show_progress=False)
            cal = sc.calibrate_query(["w10", "w25", "w50"])
            assert cal.slope > 0.0 and math.isfinite(cal.offset)
            probs = sc.get_probabilities(["w10", "w25", "w50"])
            assert probs.shape == (400,)
            assert np.all((probs >= 0.0) & (probs <= 1.0))

        # Pruned BMW retrieval must return exact same top-k doc IDs as exhaustive retrieve().
        queries = [["w5", "w40"], ["w15", "w70", "w110"], ["w3", "w99"]]
        skipped_any = False
        for q in queries:
            exact_docs, _ = exact_scorer.retrieve([q], k=10)
            pruned_docs_f, pruned_p_f, stats_f = exact_scorer.retrieve_pruned(
                q, k=10, block_size=16, intercept_method="factorized",
            )
            pruned_docs_t, pruned_p_t, stats_t = exact_scorer.retrieve_pruned(
                q, k=10, block_size=16, intercept_method="tail_sample", tail_sample_size=128,
            )
            # Compare exact BM25 scores of top-k (tie-free ordering matches identically).
            raw = exact_scorer._raw_scores(q)
            np.testing.assert_allclose(raw[pruned_docs_f], raw[exact_docs[0]], atol=1e-12)
            np.testing.assert_allclose(raw[pruned_docs_t], raw[exact_docs[0]], atol=1e-12)
            assert np.all((pruned_p_f >= 0.0) & (pruned_p_f <= 1.0))
            assert np.all((pruned_p_t >= 0.0) & (pruned_p_t <= 1.0))
            if stats_f["blocks_skipped"] > 0:
                skipped_any = True
            assert stats_t["blocks_total"] == stats_f["blocks_total"]
        assert skipped_any


class TestIndexStatisticsHelpers:
    def test_ivf_query_background_moments_exact_when_all_probed_and_accurate_partial(self) -> None:
        rng = np.random.default_rng(21)
        n_docs, dim, n_cells = 300, 32, 6
        centroids = rng.normal(size=(n_cells, dim))
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

        assignments = rng.integers(0, n_cells, size=n_docs)
        docs = centroids[assignments] + 0.35 * rng.normal(size=(n_docs, dim))
        docs /= np.linalg.norm(docs, axis=1, keepdims=True)
        query = rng.normal(size=dim)
        query /= np.linalg.norm(query)

        member_cos = np.sum(docs * centroids[assignments], axis=1)
        pops = np.bincount(assignments, minlength=n_cells).astype(np.float64)
        a_sums = np.bincount(assignments, weights=member_cos, minlength=n_cells)
        b_sums = np.bincount(assignments, weights=member_cos**2, minlength=n_cells)

        c_scores = centroids @ query
        all_sims = docs @ query
        exact_mean = float(np.mean(1.0 - all_sims))
        exact_std = float(np.std(1.0 - all_sims))

        # Probing every cell recovers exact corpus moments.
        mu_all, sd_all = ivf_query_background_moments(
            c_scores, pops, a_sums, b_sums,
            probed_cell_ids=np.arange(n_cells),
            candidate_scores=all_sims,
            candidate_cell_ids=assignments,
            candidate_member_cosines=member_cos,
        )
        assert mu_all == pytest.approx(exact_mean, abs=1e-12)
        assert sd_all == pytest.approx(exact_std, abs=1e-12)

        # Partial probe (2 of 6 cells) + excluded unprobed query copy stays accurate.
        probed = np.argsort(-c_scores)[:2]
        mask = np.isin(assignments, probed)
        unprobed_idx = int(np.flatnonzero(~mask)[0])
        mu_part, sd_part = ivf_query_background_moments(
            c_scores, pops, a_sums, b_sums,
            probed_cell_ids=probed,
            candidate_scores=all_sims[mask],
            candidate_cell_ids=assignments[mask],
            candidate_member_cosines=member_cos[mask],
            excluded_unprobed_scores=np.array([all_sims[unprobed_idx]]),
        )
        kept = np.ones(n_docs, dtype=bool)
        kept[unprobed_idx] = False
        assert abs(mu_part - float(np.mean(1.0 - all_sims[kept]))) < 0.05
        assert abs(sd_part - float(np.std(1.0 - all_sims[kept]))) < 0.05

    def test_hnsw_helpers(self) -> None:
        traj = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.0, 0.2, 0.15])
        sample = hnsw_trajectory_density_sample(
            traj, terminal_fraction=0.3, min_samples=3, duplicate_threshold=1e-6,
        )
        assert sample.size == 3
        assert np.all(sample > 1e-6)
        np.testing.assert_allclose(sample, np.array([0.15, 0.2, 0.3]))

        mu_e, sd_e = hnsw_edge_background_moments(np.array([0.3, 0.4, 0.5]))
        assert mu_e == pytest.approx(0.4)
        assert sd_e > 0.0

        mu_b, sd_b = hnsw_edge_background_moments(
            np.array([0.3, 0.5]), query_distances=np.array([0.8, 1.0]), query_weight=0.5,
        )
        assert mu_b == pytest.approx(0.65)
        assert sd_b > sd_e

        # Sparse node (longer local edge than median) gets prior > 0.5.
        assert hnsw_local_density_prior(0.8, global_median_edge=0.4) > 0.5
        assert hnsw_local_density_prior(0.4, global_median_edge=0.4) == pytest.approx(0.5)
        assert hnsw_local_density_prior(0.2, global_median_edge=0.4) < 0.5


class TestTextIdentityAndNearDuplicates:
    def test_deduplicate_merge_exclude_and_near_duplicates(self) -> None:
        doc_ids = ["d1", "d2", "d3", "d4"]
        titles = ["Paper A", "Paper A", "Paper B", "Paper C"]
        bodies = [
            "bayesian calibration converts retrieval scores into evidence",
            "bayesian calibration converts retrieval scores into evidence",
            "bayesian calibration converts retrieval scores into evidence!",  # punctuation diff
            "completely unrelated cooking recipe for sourdough bread",
        ]
        canon = deduplicate_corpus(doc_ids, bodies, titles=titles)
        assert canon.canonical_ids == ["d1", "d3", "d4"]
        assert canon.alias_to_canonical["d2"] == "d1"
        assert canon.canonical_to_aliases["d1"] == ["d1", "d2"]

        qrels = {"q1": {"d1": 1, "d2": 2}, "q1_dup": {"d1": 0, "d3": 1}}
        merged = merge_alias_judgments(
            qrels, {"q1": "q1", "q1_dup": "q1"}, canon.alias_to_canonical,
        )
        assert merged == {"q1": {"d1": 2, "d3": 1}}

        excluded = exclude_query_copies(
            "q_self",
            bodies[0],
            canon.canonical_ids,
            canon.bodies,
            query_aliases=["d4"],
        )
        assert excluded == [0, 2]

        near = find_near_duplicates(canon.bodies, threshold=0.8, shingle_size=3)
        assert len(near) == 1
        assert near[0][0] == 0 and near[0][1] == 1 and near[0][2] == pytest.approx(1.0)

        # Excluding exact text still catches near-duplicate differing by punctuation.
        near_non_exact = find_near_duplicates(
            canon.bodies, threshold=0.8, shingle_size=3, exclude_exact=True,
        )
        assert len(near_non_exact) == 1
