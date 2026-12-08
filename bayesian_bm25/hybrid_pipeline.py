#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""High-level multi-signal hybrid evidence fusion pipeline.

Brings together Sections 2, 3.5, 4, and 6.2 of "From Scores to Evidence" in
one cohesive entry point for 2 or more retrieval signals:

1. Lexical calibration via :func:`calibrate_query` where unmatched
   documents (score 0) always carry finite non-match evidence (Section 2.3);
2. Dense calibration in tail units via :func:`tail_scale` (Section 3.5) or
   bulk dispersion units, with optional pre-fusion eliteness ceilings
   (Remark 2.15);
3. Optional arbitrary additional signals (e.g. calibrated neural reranker
   or recency/metadata evidence);
4. Explicit source-prior removal (:func:`posterior_to_evidence`), followed
   by additive (:func:`fuse_evidence`, Theorem 4.3), pooled
   (:func:`log_odds_fusion`, Proposition 4.1), or correlation-aware Gaussian
   evidence fusion (Theorem 4.2) whose signal correlation is estimated on a
   uniform sample of the full corpus rather than the candidate union pool
   (Section 4.2, Section 5.3);
5. Optional post-fusion count + ceiling calibration (:func:`calibrate_count`,
   Corollary 2.12, Section 4.3) and application-layer answerability gating
   (:func:`apply_answerability_gate`, Remark 2.7, Section 6.2).

Ranking scores, posterior log-odds, and probabilities are returned as
separate fields so strong candidates never suffer saturation ties.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from bayesian_bm25.calibration_context import CalibrationContext
from bayesian_bm25.count_calibration import CountCalibration, calibrate_count
from bayesian_bm25.evidence_fusion import fuse_evidence, posterior_to_evidence
from bayesian_bm25.fusion import (
    confidence_exponent,
    effective_signal_count,
    evidence_correlation,
    gaussian_evidence_weights,
    log_odds_fusion,
)
from bayesian_bm25.query_calibration import QueryCalibration, calibrate_query
from bayesian_bm25.query_prior import (
    QueryPriorProvider,
    apply_answerability_gate,
)
from bayesian_bm25.tail_scale import tail_scale

_VALID_FUSION_MODES = ("pooled", "additive", "gaussian")
_VALID_DENSE_UNITS = ("tail", "bulk")


@dataclass(frozen=True)
class HybridFusionResult:
    """Structured output of :class:`HybridEvidencePipeline`."""

    ranking_scores: np.ndarray
    posterior_log_odds: np.ndarray
    probabilities: np.ndarray
    fused_evidence: np.ndarray
    signal_names: tuple[str, ...]
    signal_evidence: dict[str, np.ndarray]
    effective_signals: float
    fusion_exponent: float | None
    fusion_coefficients: np.ndarray | None
    correlation_matrix: np.ndarray | None
    post_fusion_calibration: CountCalibration | None
    answerable_probability: float
    context: CalibrationContext


class HybridEvidencePipeline:
    """Cohesive hybrid evidence calibration and fusion for 2+ signals.

    Parameters
    ----------
    expected_relevant : float
        Default expected relevant count ``R_q`` over the reference
        population.
    ceiling : float
        Default post-fusion relevance ceiling ``omega in (0, 1]`` (incomplete
        judgment / PU reading of Remark 2.15) applied after fusion when
        ``post_fusion_consistency=True``.
    lexical_ceiling : float
        Optional pre-fusion eliteness ceiling in ``(0, 1]`` applied to the
        lexical channel before fusion (Remark 2.15), capping lexical LLR at
        ``logit(lexical_ceiling) - logit(pi_q)`` so a single lexical outlier
        cannot dominate other signals. Defaults to ``1.0`` (uncapped).
    dense_ceiling : float
        Optional pre-fusion eliteness ceiling in ``(0, 1]`` applied to the
        dense channel before fusion (Remark 2.15). Defaults to ``1.0``.
    fusion : str
        How prior-free evidence logits are combined:

        - ``"pooled"`` (default): confidence-scaled Logarithmic Opinion
          Pool (Section 4.1) with exponent ``alpha`` (fixed or derived from
          corpus correlation via Theorem 4.2);
        - ``"additive"``: unit-weight addition of prior-free evidence with
          the target prior included once (Theorem 4.3);
        - ``"gaussian"``: signed correlation-aware linear weights
          ``v = T^-1 Omega^-1 tau`` (Theorem 4.2).
    alpha : float or str
        Confidence exponent for ``fusion="pooled"``. ``"auto"`` uses 0.5;
        ``"correlation"`` estimates pairwise correlation on a uniform corpus
        sample and computes :func:`confidence_exponent`.
    post_fusion_consistency : bool
        When True (default), re-solve one intercept (and apply ``ceiling``)
        over the reference population after fusion (Section 4.3, Corollary 2.12).
    dense_unit : str
        Dense score unit for :meth:`fuse_lexical_dense`: ``"tail"``
        (mean excess via :func:`tail_scale`, Section 3.5) or ``"bulk"``
        (standard deviation across the corpus).
    tail_depth : int
        Number of top dense scores used to compute ``tail_scale`` (default 100).
    prior_provider : QueryPriorProvider or None
        Optional application-layer provider supplying per-query counts or
        prevalences, slopes, ceilings, and answerability probabilities
        (Section 6.2).
    """

    def __init__(
        self,
        *,
        expected_relevant: float = 1.0,
        ceiling: float = 1.0,
        lexical_ceiling: float = 1.0,
        dense_ceiling: float = 1.0,
        fusion: str = "pooled",
        alpha: float | str = "correlation",
        post_fusion_consistency: bool = True,
        dense_unit: str = "tail",
        tail_depth: int = 100,
        prior_provider: QueryPriorProvider | None = None,
    ) -> None:
        if not math.isfinite(expected_relevant) or expected_relevant <= 0.0:
            raise ValueError("expected_relevant must be positive and finite")
        if not math.isfinite(ceiling) or not (0.0 < ceiling <= 1.0):
            raise ValueError("ceiling must be finite and in (0, 1]")
        if not math.isfinite(lexical_ceiling) or not (0.0 < lexical_ceiling <= 1.0):
            raise ValueError("lexical_ceiling must be finite and in (0, 1]")
        if not math.isfinite(dense_ceiling) or not (0.0 < dense_ceiling <= 1.0):
            raise ValueError("dense_ceiling must be finite and in (0, 1]")
        if fusion not in _VALID_FUSION_MODES:
            raise ValueError(f"fusion must be one of {_VALID_FUSION_MODES}, got {fusion!r}")
        if dense_unit not in _VALID_DENSE_UNITS:
            raise ValueError(f"dense_unit must be one of {_VALID_DENSE_UNITS}, got {dense_unit!r}")
        if tail_depth < 2:
            raise ValueError("tail_depth must be >= 2")
        if isinstance(alpha, str) and alpha not in ("auto", "correlation"):
            raise ValueError("string alpha must be 'auto' or 'correlation'")
        if not isinstance(alpha, str) and not math.isfinite(float(alpha)):
            raise ValueError("alpha must be finite")

        self.expected_relevant = float(expected_relevant)
        self.ceiling = float(ceiling)
        self.lexical_ceiling = float(lexical_ceiling)
        self.dense_ceiling = float(dense_ceiling)
        self.fusion = fusion
        self.alpha = alpha
        self.post_fusion_consistency = bool(post_fusion_consistency)
        self.dense_unit = dense_unit
        self.tail_depth = int(tail_depth)
        self.prior_provider = prior_provider

    def fuse_signals(
        self,
        evidence_by_signal: Mapping[str, np.ndarray],
        *,
        source_priors: Mapping[str, float] | None = None,
        expected_relevant: float | None = None,
        ceiling: float | None = None,
        answerable_probability: float | None = None,
        weights: Sequence[float] | np.ndarray | None = None,
        strengths: Sequence[float] | np.ndarray | None = None,
        population_weights: np.ndarray | None = None,
        correlation_sample_size: int = 2000,
        seed: int = 42,
        query: object | None = None,
        context: CalibrationContext | None = None,
    ) -> HybridFusionResult:
        """Fuse two or more signals over a common reference population.

        Parameters
        ----------
        evidence_by_signal : mapping of signal_name -> 1D array of length N
            Either prior-free evidence logits (when ``source_priors is None``)
            or posterior log-odds (when ``source_priors`` supplies each
            signal's source prior log-odds, which are removed before fusion).
        source_priors : mapping of signal_name -> float, or None
            Optional per-signal source prior log-odds removed via
            :func:`posterior_to_evidence`.
        """
        if not evidence_by_signal:
            raise ValueError("evidence_by_signal must not be empty")

        names = tuple(evidence_by_signal.keys())
        columns: list[np.ndarray] = []
        n_docs: int | None = None
        for name in names:
            col = np.asarray(evidence_by_signal[name], dtype=np.float64).ravel()
            if n_docs is None:
                n_docs = col.size
                if n_docs == 0:
                    raise ValueError("signal arrays must not be empty")
            elif col.size != n_docs:
                raise ValueError(f"signal {name!r} length {col.size} != {n_docs}")
            if source_priors is not None and name in source_priors:
                col = np.asarray(
                    posterior_to_evidence(col, float(source_priors[name])),
                    dtype=np.float64,
                )
            columns.append(col)

        assert n_docs is not None
        pop_size = (
            float(n_docs)
            if population_weights is None
            else float(np.sum(np.asarray(population_weights, dtype=np.float64)))
        )

        # Resolve query prior from provider if configured.
        r_q = self.expected_relevant
        cap = self.ceiling
        gamma_q = 1.0
        base_context = context
        if self.prior_provider is not None and query is not None:
            qp = self.prior_provider.prior_for_query(
                query, population_size=pop_size,
            ).resolve_for_population(pop_size)
            assert qp.expected_relevant is not None
            r_q = qp.expected_relevant
            gamma_q = qp.answerable_probability
            if qp.ceiling is not None:
                cap = qp.ceiling
            if base_context is None:
                base_context = qp.context
        if expected_relevant is not None:
            r_q = float(expected_relevant)
        if ceiling is not None:
            cap = float(ceiling)
        if answerable_probability is not None:
            gamma_q = float(answerable_probability)

        if not (0.0 < r_q < cap * pop_size):
            raise ValueError(
                f"expected_relevant ({r_q}) must lie in (0, ceiling * population_size)"
            )
        prior_logit = math.log(r_q) - math.log(pop_size - r_q)

        matrix = np.column_stack(columns)
        n_signals = len(names)
        corr_matrix: np.ndarray | None = None

        need_corr = n_signals >= 2 and (
            self.fusion == "gaussian" or (self.fusion == "pooled" and self.alpha == "correlation")
        )
        if need_corr:
            # Uniform sample over the full corpus (never the candidate pool).
            if n_docs > correlation_sample_size:
                rng = np.random.default_rng(seed)
                sample_idx = rng.choice(n_docs, size=correlation_sample_size, replace=False)
                sample_mat = matrix[sample_idx]
            else:
                sample_mat = matrix
            try:
                corr_matrix = evidence_correlation(sample_mat)
            except ValueError:
                corr_matrix = None

        fusion_exponent: float | None = None
        fusion_coeffs: np.ndarray | None = None

        if n_signals == 1:
            fused_ev = matrix[:, 0].copy()
            n_eff = 1.0
            fused_lo = fused_ev + prior_logit
        elif self.fusion == "additive":
            fusion_coeffs = np.ones(n_signals, dtype=np.float64)
            fused_ev = np.sum(matrix, axis=-1)
            fused_lo = np.asarray(
                fuse_evidence(matrix, prior_logit=prior_logit, coefficients=fusion_coeffs),
                dtype=np.float64,
            )
            n_eff = float(n_signals)
        elif self.fusion == "gaussian":
            tau = (
                np.ones(n_signals, dtype=np.float64)
                if strengths is None
                else np.asarray(strengths, dtype=np.float64).ravel()
            )
            if corr_matrix is not None:
                try:
                    fusion_coeffs = gaussian_evidence_weights(tau, corr_matrix)
                    n_eff = effective_signal_count(n_signals, corr_matrix)
                except ValueError:
                    fusion_coeffs = np.ones(n_signals, dtype=np.float64)
                    n_eff = float(n_signals)
            else:
                fusion_coeffs = np.ones(n_signals, dtype=np.float64)
                n_eff = float(n_signals)
            fused_ev = np.sum(matrix * fusion_coeffs[np.newaxis, :], axis=-1)
            fused_lo = np.asarray(
                fuse_evidence(matrix, prior_logit=prior_logit, coefficients=fusion_coeffs),
                dtype=np.float64,
            )
        else:
            # Pooled Log-OP (Section 4.1).
            if self.alpha == "correlation":
                if corr_matrix is not None:
                    try:
                        n_eff = effective_signal_count(n_signals, corr_matrix)
                        fusion_exponent = confidence_exponent(n_signals, corr_matrix)
                    except ValueError:
                        fusion_exponent = 0.5
                        n_eff = float(n_signals**0.5)
                else:
                    fusion_exponent = 0.5
                    n_eff = float(n_signals**0.5)
            elif self.alpha == "auto":
                fusion_exponent = 0.5
                n_eff = float(n_signals**0.5)
            else:
                fusion_exponent = float(self.alpha)
                n_eff = float(n_signals**fusion_exponent)
            w_arr = None if weights is None else np.asarray(weights, dtype=np.float64)
            fused_ev = np.asarray(
                log_odds_fusion(matrix, alpha=fusion_exponent, weights=w_arr),
                dtype=np.float64,
            )
            fused_lo = fused_ev + prior_logit

        resolved_context = (
            CalibrationContext(
                reference_population="corpus",
                count_source="supplied",
                slope_source="convention",
                ceiling_source="supplied" if cap < 1.0 else "convention",
                relevance_target="judged_relevance",
            )
            if base_context is None
            else base_context
        )

        post_cal: CountCalibration | None = None
        if self.post_fusion_consistency:
            post_cal = calibrate_count(
                fused_ev,
                r_q,
                ceiling=cap,
                weights=population_weights,
                context=resolved_context,
            )
            ranking = np.asarray(post_cal.ranking_score(fused_ev), dtype=np.float64)
            cond_log_odds = np.asarray(post_cal.log_odds(fused_ev), dtype=np.float64)
        else:
            ranking = fused_lo
            cond_log_odds = fused_lo

        final_log_odds = np.asarray(
            apply_answerability_gate(
                cond_log_odds, gamma_q, from_log_odds=True, return_log_odds=True,
            ),
            dtype=np.float64,
        )
        final_probs = np.asarray(
            apply_answerability_gate(
                cond_log_odds, gamma_q, from_log_odds=True, return_log_odds=False,
            ),
            dtype=np.float64,
        )

        return HybridFusionResult(
            ranking_scores=ranking,
            posterior_log_odds=final_log_odds,
            probabilities=final_probs,
            fused_evidence=fused_ev,
            signal_names=names,
            signal_evidence={name: col for name, col in zip(names, columns, strict=True)},
            effective_signals=float(n_eff),
            fusion_exponent=fusion_exponent,
            fusion_coefficients=fusion_coeffs,
            correlation_matrix=corr_matrix,
            post_fusion_calibration=post_cal,
            answerable_probability=float(gamma_q),
            context=resolved_context,
        )

    def fuse_lexical_dense(
        self,
        bm25_scores: np.ndarray,
        dense_similarities: np.ndarray,
        *,
        extra_signals: Mapping[str, np.ndarray] | None = None,
        extra_source_priors: Mapping[str, float] | None = None,
        lexical_kappa: float = 1.0,
        dense_kappa: float = 1.0,
        lexical_ceiling: float | None = None,
        dense_ceiling: float | None = None,
        expected_relevant: float | None = None,
        ceiling: float | None = None,
        answerable_probability: float | None = None,
        fallback_lexical_scale: float | None = None,
        fallback_dense_scale: float | None = None,
        weights: Sequence[float] | np.ndarray | None = None,
        correlation_sample_size: int = 2000,
        seed: int = 42,
        query: object | None = None,
        context: CalibrationContext | None = None,
    ) -> tuple[HybridFusionResult, QueryCalibration, QueryCalibration]:
        """Calibrate BM25 + dense similarities (plus optional extra signals) and fuse.

        Unmatched BM25 documents (score 0) always receive their consistent
        non-match evidence (Section 2.3). Dense similarities default to tail
        units via :func:`tail_scale` (Section 3.5). Optional ``lexical_ceiling``
        and ``dense_ceiling`` apply pre-fusion eliteness saturation per channel
        (Remark 2.15), independently of the post-fusion ``ceiling``.

        Returns ``(result, lexical_calibration, dense_calibration)``.
        """
        lex = np.asarray(bm25_scores, dtype=np.float64).ravel()
        den = np.asarray(dense_similarities, dtype=np.float64).ravel()
        if lex.shape != den.shape or lex.size == 0:
            raise ValueError("bm25_scores and dense_similarities must be non-empty matching arrays")

        pop_size = float(lex.size)
        r_q = self.expected_relevant if expected_relevant is None else float(expected_relevant)
        if self.prior_provider is not None and query is not None and expected_relevant is None:
            qp = self.prior_provider.prior_for_query(
                query, population_size=pop_size,
            ).resolve_for_population(pop_size)
            assert qp.expected_relevant is not None
            r_q = qp.expected_relevant

        lex_cap = self.lexical_ceiling if lexical_ceiling is None else float(lexical_ceiling)
        den_cap = self.dense_ceiling if dense_ceiling is None else float(dense_ceiling)

        matched = lex > 0.0
        lex_cal = calibrate_query(
            lex,
            kappa=lexical_kappa,
            expected_relevant=r_q,
            ceiling=lex_cap,
            match_mask=matched if np.any(matched) else None,
            fallback_scale=fallback_lexical_scale if fallback_lexical_scale is not None else 1.0,
        )

        if self.dense_unit == "tail":
            d_scale = tail_scale(den, k=min(self.tail_depth, den.size))
            if not (d_scale > 0.0):
                d_scale = (
                    float(fallback_dense_scale)
                    if fallback_dense_scale is not None and fallback_dense_scale > 0.0
                    else None
                )
        else:
            d_scale = None

        den_cal = calibrate_query(
            den,
            kappa=dense_kappa,
            expected_relevant=r_q,
            ceiling=den_cap,
            scale=d_scale,
            fallback_scale=fallback_dense_scale if fallback_dense_scale is not None else 1.0,
        )

        signals: dict[str, np.ndarray] = {
            "lexical": np.asarray(lex_cal.evidence(lex), dtype=np.float64),
            "dense": np.asarray(den_cal.evidence(den), dtype=np.float64),
        }
        priors: dict[str, float] = {}
        if extra_signals:
            for name, arr in extra_signals.items():
                signals[name] = np.asarray(arr, dtype=np.float64).ravel()
                if extra_source_priors and name in extra_source_priors:
                    priors[name] = float(extra_source_priors[name])

        strengths = None
        if self.fusion == "gaussian":
            strengths = [float(lexical_kappa), float(dense_kappa)] + [
                1.0 for _ in (extra_signals or {})
            ]

        result = self.fuse_signals(
            signals,
            source_priors=priors or None,
            expected_relevant=expected_relevant,
            ceiling=ceiling,
            answerable_probability=answerable_probability,
            weights=weights,
            strengths=strengths,
            correlation_sample_size=correlation_sample_size,
            seed=seed,
            query=query,
            context=context,
        )
        return result, lex_cal, den_cal
