#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Tests for QueryPrior, HybridEvidencePipeline, MultiFieldScorer parity, and new benchmarks."""

from __future__ import annotations

import numpy as np
import pytest

from bayesian_bm25 import (
    ConstantQueryPriorProvider,
    HybridEvidencePipeline,
    MultiFieldScorer,
    QueryPrior,
    apply_answerability_gate,
)
from benchmarks.additional.holdout_eval import (
    DEVELOPMENT_COLLECTIONS,
    protocol_fingerprint,
    run_synthetic_holdout,
)
from benchmarks.additional.pruned_latency import run_synthetic as run_pruned_latency_synthetic
from benchmarks.hnsw_ablation import run_synthetic_ablation
from benchmarks.multi_signal_fusion import run_multi_signal_benchmark


class TestQueryPriorAndAnswerabilityGate:
    def test_unanswerable_and_partial_answerability_gate(self) -> None:
        lo = np.array([4.0, 0.0, -3.0], dtype=np.float64)
        probs = 1.0 / (1.0 + np.exp(-lo))

        # gamma = 0 -> exact zero prob and -inf log-odds.
        np.testing.assert_array_equal(
            apply_answerability_gate(lo, 0.0, from_log_odds=True, return_log_odds=False),
            np.zeros(3),
        )
        assert np.all(
            np.isneginf(
                apply_answerability_gate(lo, 0.0, from_log_odds=True, return_log_odds=True)
            )
        )

        # gamma = 1 -> identity.
        np.testing.assert_allclose(
            apply_answerability_gate(lo, 1.0, from_log_odds=True, return_log_odds=True), lo,
        )

        # 0 < gamma < 1 -> exact log-odds matching logit(gamma * sigmoid(lo)).
        gamma = 0.4
        gated_lo = apply_answerability_gate(lo, gamma, from_log_odds=True, return_log_odds=True)
        gated_p = apply_answerability_gate(lo, gamma, from_log_odds=True, return_log_odds=False)
        expected_p = gamma * probs
        np.testing.assert_allclose(gated_p, expected_p, rtol=1e-12)
        np.testing.assert_allclose(
            1.0 / (1.0 + np.exp(-gated_lo)), expected_p, rtol=1e-12,
        )

        qp = QueryPrior(expected_relevant=2.5, answerable_probability=0.6, ceiling=0.7)
        assert qp.unconditional_expected_relevant == pytest.approx(1.5)


class TestHybridEvidencePipeline:
    def test_pooled_additive_and_gaussian_fusion_with_extra_signal_and_gate(self) -> None:
        rng = np.random.default_rng(7)
        n = 300
        bm25 = np.where(rng.random(n) < 0.25, rng.gamma(2.0, 2.0, size=n), 0.0)
        dense = rng.normal(0.25, 0.12, size=n)
        dense[:5] += 0.55
        bm25[:5] += 8.0
        reranker_lo = rng.normal(-4.0, 1.0, size=n)
        reranker_lo[:5] += 6.0

        provider = ConstantQueryPriorProvider(
            QueryPrior(expected_relevant=3.0, answerable_probability=0.8, ceiling=0.7)
        )

        for mode in ("pooled", "additive", "gaussian"):
            pipe = HybridEvidencePipeline(
                fusion=mode,
                alpha="correlation",
                dense_unit="tail",
                tail_depth=50,
                prior_provider=provider,
            )
            res, lex_cal, den_cal = pipe.fuse_lexical_dense(
                bm25,
                dense,
                extra_signals={"reranker": reranker_lo},
                extra_source_priors={"reranker": -4.0},
                query="q-1",
            )
            assert res.signal_names == ("lexical", "dense", "reranker")
            assert res.probabilities.shape == (n,)
            assert res.ranking_scores.shape == (n,)
            assert res.answerable_probability == pytest.approx(0.8)
            # Unconditional sum equals answerable_probability * expected_relevant.
            assert float(np.sum(res.probabilities)) == pytest.approx(0.8 * 3.0, rel=1e-5)
            assert float(np.max(res.probabilities)) <= 0.8 * 0.7 + 1e-9
            assert lex_cal.population_size == float(n)
            assert den_cal.population_size == float(n)
            # Planted positives rank at the top.
            top5 = set(np.argsort(-res.ranking_scores)[:5].tolist())
            assert len(top5 & {0, 1, 2, 3, 4}) >= 4

    def test_unanswerable_query_via_override(self) -> None:
        rng = np.random.default_rng(13)
        bm25 = np.where(rng.random(100) < 0.3, rng.gamma(2.0, 1.5, size=100), 0.0)
        dense = rng.normal(0.1, 0.1, size=100)
        pipe = HybridEvidencePipeline(expected_relevant=1.0, ceiling=0.6)
        res, _, _ = pipe.fuse_lexical_dense(bm25, dense, answerable_probability=0.0)
        np.testing.assert_array_equal(res.probabilities, np.zeros(100))
        assert np.all(np.isneginf(res.posterior_log_odds))
        assert np.all(np.isfinite(res.ranking_scores))


class TestMultiFieldScorerParity:
    def test_query_overrides_explain_and_correlation_alpha(self) -> None:
        docs = [
            {"title": ["bayesian", "calibration"], "body": ["scores", "evidence", "bayesian"]},
            {"title": ["neural", "networks"], "body": ["deep", "learning", "models"]},
            {"title": ["retrieval", "ranking"], "body": ["bm25", "calibration", "search"]},
            {"title": ["database", "index"], "body": ["sql", "storage", "query"]},
            {"title": ["bayesian", "fusion"], "body": ["log", "odds", "evidence", "search"]},
        ]
        scorer = MultiFieldScorer(
            fields=["title", "body"],
            field_weights={"title": 0.4, "body": 0.6},
            calibration="query",
            alpha="correlation",
            expected_relevant=1.0,
            ceiling=0.8,
        )
        scorer.index(docs, show_progress=False)

        probs = scorer.get_probabilities(["bayesian", "calibration"], expected_relevant=1.5)
        assert float(np.sum(probs)) == pytest.approx(1.5, rel=1e-5)
        assert float(np.max(probs)) <= 0.8 + 1e-9

        result = scorer.retrieve(
            ["bayesian", "calibration"], k=3, expected_relevant=1.2, ceiling=0.6, explain=True,
        )
        assert result.doc_ids.shape == (1, 3)
        assert result.ranking_scores.shape == (1, 3)
        assert result.posterior_log_odds.shape == (1, 3)
        assert float(np.max(result.probabilities)) <= 0.6 + 1e-9
        assert np.all(np.diff(result.ranking_scores[0]) <= 1e-12)


class TestNewBenchmarksSmoke:
    def test_hnsw_ablation_synthetic(self) -> None:
        res = run_synthetic_ablation(n_docs=180, n_queries=8, dim=24, seed=7)
        assert "hnsw_knn_density_prior" in res["methods"]
        assert "hnsw_local_edge_prior" in res["methods"]
        assert "hnsw_trajectory_sample" in res["methods"]
        assert "hnsw_tail_log_linear" in res["methods"]
        for stats in res["methods"].values():
            assert 0.0 <= stats["ndcg@10"] <= 1.0
            assert stats["ece"] >= 0.0

    def test_pruned_latency_synthetic(self) -> None:
        res = run_pruned_latency_synthetic(n_docs=300, n_queries=5, vocab_size=120, dim=16, seed=7)
        assert res["topk_exact_match_rate"] == pytest.approx(1.0)
        assert res["bmw_mean_skip_rate"] >= 0.0
        assert res["ivf_mean_distance_abs_err"] < 0.1

    def test_holdout_eval_guard_and_synthetic(self) -> None:
        fp = protocol_fingerprint()
        assert len(fp) == 64
        assert "scifact" in DEVELOPMENT_COLLECTIONS
        assert "trec-covid" not in DEVELOPMENT_COLLECTIONS
        res = run_synthetic_holdout(n_docs=200, n_queries=15, seed=7)
        assert res["protocol_fingerprint"] == fp
        assert res["n_queries"] == 15
        assert res["ranking_ndcg@10"]["pooled_tail"] > 0.4
        assert "ceiling_30_sure" in res["head_calibration"]

    def test_multi_signal_fusion_benchmark(self) -> None:
        res = run_multi_signal_benchmark(n_docs=250, n_queries=16, seed=7)
        assert res["unanswerable_fraction"] > 0.0
        m = res["methods"]
        assert "pooled_correlation" in m
        assert "gaussian_theorem_4_2" in m
        assert "gaussian_with_ceiling_and_gate" in m
        for stats in m.values():
            assert 0.0 <= stats["ndcg@10_answerable"] <= 1.0
            assert stats["mean_effective_signals"] >= 1.0
            assert "mean_max_prob_answerable" in stats
            assert "top1_answerability_auroc" in stats
