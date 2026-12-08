#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Per-term index statistics for O(|q|) factorized lexical calibration.

Implements the factorized CGF approximation of Section 2.3 of "From Scores to
Evidence". Storing per-term document frequency, first and second moments,
and a compact posting-weight summary at index time allows computing both
the factorized dispersion ``sigma_q`` and the dilute cumulant generating
function

    psi_q(alpha) = sum_{t in q} log(1 - p_t + p_t * E[exp(alpha * w_t) | t in d])

in ``O(|q|)`` time before any posting list is scanned, supplying immediate
WAND and Block-Max WAND pruning bounds (Theorem 2.10). Because positively
associated query terms make the factorized CGF a lower bound on the exact
CGF (Esary et al., 1967), the resulting offset is a fast approximation that
errs toward overconfidence and should be validated when exact probabilities
are required.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from bayesian_bm25.calibration_context import CalibrationContext
from bayesian_bm25.query_calibration import QueryCalibration

_VARIANCE_RELATIVE_TOLERANCE = 1e-12


class TermIndexStatistics:
    """Compact per-term BM25 posting statistics computed at index time."""

    def __init__(
        self,
        *,
        n_docs: int,
        doc_freq: np.ndarray,
        mean_weight: np.ndarray,
        second_moment: np.ndarray,
        max_weight: np.ndarray,
        bin_centers: np.ndarray,
        bin_probs: np.ndarray,
    ) -> None:
        if n_docs < 1:
            raise ValueError(f"n_docs must be >= 1, got {n_docs}")
        self.n_docs = int(n_docs)
        self.doc_freq = np.asarray(doc_freq, dtype=np.int64)
        self.mean_weight = np.asarray(mean_weight, dtype=np.float64)
        self.second_moment = np.asarray(second_moment, dtype=np.float64)
        self.max_weight = np.asarray(max_weight, dtype=np.float64)
        self.bin_centers = np.asarray(bin_centers, dtype=np.float64)
        self.bin_probs = np.asarray(bin_probs, dtype=np.float64)
        self.n_terms = int(self.doc_freq.size)

    @classmethod
    def build_from_csr(
        cls,
        indptr: np.ndarray,
        data: np.ndarray,
        n_docs: int,
        *,
        n_bins: int = 8,
    ) -> TermIndexStatistics:
        """Build per-term statistics in one pass over CSR posting arrays.

        Parameters
        ----------
        indptr : array of shape (n_terms + 1,)
            Posting-list slice offsets per term.
        data : array of shape (nnz,)
            Positive BM25 term contributions for each posting.
        n_docs : int
            Number of documents in the indexed corpus.
        n_bins : int
            Number of histogram bins per term used to approximate the
            per-term moment generating function ``E[exp(alpha * w_t)]``
            at arbitrary query slopes in ``O(n_bins)`` time.
        """
        if n_docs < 1:
            raise ValueError(f"n_docs must be >= 1, got {n_docs}")
        if n_bins < 1:
            raise ValueError(f"n_bins must be >= 1, got {n_bins}")

        ptr = np.asarray(indptr, dtype=np.int64).ravel()
        vals = np.asarray(data, dtype=np.float64).ravel()
        n_terms = max(int(ptr.size - 1), 0)

        doc_freq = np.zeros(n_terms, dtype=np.int64)
        mean_weight = np.zeros(n_terms, dtype=np.float64)
        second_moment = np.zeros(n_terms, dtype=np.float64)
        max_weight = np.zeros(n_terms, dtype=np.float64)
        bin_centers = np.zeros((n_terms, n_bins), dtype=np.float64)
        bin_probs = np.zeros((n_terms, n_bins), dtype=np.float64)

        for term_idx in range(n_terms):
            start, end = int(ptr[term_idx]), int(ptr[term_idx + 1])
            if end <= start:
                continue
            w = vals[start:end]
            df = w.size
            doc_freq[term_idx] = df
            mean_weight[term_idx] = float(np.mean(w))
            second_moment[term_idx] = float(np.mean(w * w))
            w_min = float(np.min(w))
            w_max = float(np.max(w))
            max_weight[term_idx] = w_max

            if df <= n_bins:
                bin_centers[term_idx, :df] = w
                bin_probs[term_idx, :df] = 1.0 / df
            elif w_max - w_min <= 1e-12:
                bin_centers[term_idx, 0] = mean_weight[term_idx]
                bin_probs[term_idx, 0] = 1.0
            else:
                counts, edges = np.histogram(w, bins=n_bins, range=(w_min, w_max))
                # Use exact within-bin means so moments match tightly.
                bin_idx = np.clip(
                    np.floor((w - w_min) / (w_max - w_min) * n_bins).astype(np.int64),
                    0,
                    n_bins - 1,
                )
                sums = np.bincount(bin_idx, weights=w, minlength=n_bins)
                cnts = np.bincount(bin_idx, minlength=n_bins)
                nonzero = cnts > 0
                centres = 0.5 * (edges[:-1] + edges[1:])
                centres[nonzero] = sums[nonzero] / cnts[nonzero]
                bin_centers[term_idx] = centres
                bin_probs[term_idx] = cnts / float(df)

        return cls(
            n_docs=n_docs,
            doc_freq=doc_freq,
            mean_weight=mean_weight,
            second_moment=second_moment,
            max_weight=max_weight,
            bin_centers=bin_centers,
            bin_probs=bin_probs,
        )

    def query_moments(
        self,
        term_ids: Sequence[int] | np.ndarray,
        term_counts: Sequence[float] | np.ndarray | None = None,
    ) -> tuple[float, float, float]:
        """Factorized matching-score dispersion, mean, and match fraction.

        Returns ``(sigma_matched, mean_matched, match_fraction)``.
        """
        tids = np.asarray(term_ids, dtype=np.int64).ravel()
        if tids.size == 0:
            return 0.0, 0.0, 0.0
        if term_counts is None:
            unique_ids, counts = np.unique(tids, return_counts=True)
            mults = counts.astype(np.float64)
        else:
            unique_ids = tids
            mults = np.asarray(term_counts, dtype=np.float64).ravel()
            if mults.shape != unique_ids.shape:
                raise ValueError("term_counts must match term_ids shape")

        mean = 0.0
        variance = 0.0
        log_no_match = 0.0
        has_active = False
        for tid, mult in zip(unique_ids, mults, strict=True):
            tid_i = int(tid)
            if tid_i < 0 or tid_i >= self.n_terms:
                continue
            df = int(self.doc_freq[tid_i])
            if df <= 0 or mult <= 0.0:
                continue
            has_active = True
            p = df / float(self.n_docs)
            first = mult * float(self.mean_weight[tid_i])
            second = (mult * mult) * float(self.second_moment[tid_i])
            mean += p * first
            variance += p * second - (p * first) ** 2
            log_no_match += math.log1p(-min(p, 1.0 - 1e-12))

        if not has_active:
            return 0.0, 0.0, 0.0
        matched = -math.expm1(log_no_match)
        if matched <= 0.0:
            return 0.0, 0.0, 0.0
        mean_matched = mean / matched
        second_matched = (variance + mean * mean) / matched
        variance_matched = second_matched - mean_matched * mean_matched
        if variance_matched <= _VARIANCE_RELATIVE_TOLERANCE * max(second_matched, 1e-30):
            return 0.0, mean_matched, matched
        return math.sqrt(variance_matched), mean_matched, matched

    def factorized_cgf(
        self,
        term_ids: Sequence[int] | np.ndarray,
        slope: float,
        term_counts: Sequence[float] | np.ndarray | None = None,
    ) -> float:
        """Factorized cumulant generating function ``psi_q(slope)`` (Section 2.3)."""
        if not math.isfinite(slope) or slope < 0.0:
            raise ValueError("slope must be finite and non-negative")
        tids = np.asarray(term_ids, dtype=np.int64).ravel()
        if tids.size == 0 or slope == 0.0:
            return 0.0
        if term_counts is None:
            unique_ids, counts = np.unique(tids, return_counts=True)
            mults = counts.astype(np.float64)
        else:
            unique_ids = tids
            mults = np.asarray(term_counts, dtype=np.float64).ravel()
            if mults.shape != unique_ids.shape:
                raise ValueError("term_counts must match term_ids shape")

        psi = 0.0
        for tid, mult in zip(unique_ids, mults, strict=True):
            tid_i = int(tid)
            if tid_i < 0 or tid_i >= self.n_terms:
                continue
            df = int(self.doc_freq[tid_i])
            if df <= 0 or mult <= 0.0:
                continue
            p = df / float(self.n_docs)
            probs = self.bin_probs[tid_i]
            active = probs > 0.0
            exponents = slope * mult * self.bin_centers[tid_i, active]
            # Stable computation of log(1 - p + p * sum_b probs[b] * exp(exponents[b])).
            peak = float(np.max(exponents))
            if peak > 30.0:
                log_mgf = peak + math.log(float(np.dot(probs[active], np.exp(exponents - peak))))
                if p < 1.0:
                    psi += float(np.logaddexp(math.log1p(-p), math.log(p) + log_mgf))
                else:
                    psi += log_mgf
            else:
                expm1_mean = float(np.dot(probs[active], np.expm1(exponents)))
                psi += math.log1p(p * expm1_mean)
        return float(psi)

    def factorized_calibration(
        self,
        term_ids: Sequence[int] | np.ndarray,
        *,
        term_counts: Sequence[float] | np.ndarray | None = None,
        kappa: float = 1.0,
        expected_relevant: float = 1.0,
        ceiling: float = 1.0,
        fallback_scale: float | None = None,
        context: CalibrationContext | None = None,
    ) -> QueryCalibration:
        """Build an ``O(|q|)`` factorized ``QueryCalibration`` before reading postings."""
        if not math.isfinite(kappa) or kappa <= 0.0:
            raise ValueError("kappa must be positive and finite")
        if not math.isfinite(ceiling) or not (0.0 < ceiling <= 1.0):
            raise ValueError("ceiling must be finite and in (0, 1]")
        if not math.isfinite(expected_relevant) or not (
            0.0 < expected_relevant < ceiling * self.n_docs
        ):
            raise ValueError(
                "expected_relevant must lie strictly between 0 and ceiling * n_docs"
            )

        sigma, _, _ = self.query_moments(term_ids, term_counts=term_counts)
        if not (sigma > 0.0):
            if fallback_scale is None or not (fallback_scale > 0.0):
                raise ValueError(
                    "factorized dispersion is zero; supply fallback_scale"
                )
            sigma = float(fallback_scale)

        alpha_q = float(kappa) / sigma
        psi = self.factorized_cgf(term_ids, alpha_q, term_counts=term_counts)
        latent_count = float(expected_relevant) / float(ceiling)
        offset = psi + math.log(self.n_docs) - math.log(latent_count)

        resolved_context = (
            CalibrationContext(
                reference_population="corpus_factorized",
                count_source="supplied",
                slope_source="factorized_index_statistics",
                ceiling_source="supplied" if ceiling < 1.0 else "convention",
                relevance_target="judged_relevance",
            )
            if context is None
            else context
        )
        return QueryCalibration(
            slope=alpha_q,
            offset=float(offset),
            prevalence=float(expected_relevant) / float(self.n_docs),
            expected_relevant=float(expected_relevant),
            population_size=float(self.n_docs),
            scale=sigma,
            kappa=float(kappa),
            ceiling=float(ceiling),
            context=resolved_context,
        )
