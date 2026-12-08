#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Block-level BM25 bounds."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from bayesian_bm25.probability import BayesianProbabilityTransform
from bayesian_bm25.query_calibration import QueryCalibration


class BlockMaxIndex:
    """Block-max index for BMW-style upper bounds (Theorem 2.10).

    Partitions documents into fixed-size blocks and stores per-block
    maximum BM25 contribution for each term.  Block-level upper bounds
    are tighter than global WAND upper bounds because they exploit
    locality in the posting list.

    Supports both dense score matrices (:meth:`build`) and sparse CSR
    posting arrays (:meth:`build_sparse`), and computes exact bounds in
    latent ranking score, posterior log-odds, or probability space for
    both :class:`QueryCalibration` and :class:`BayesianProbabilityTransform`.

    Parameters
    ----------
    block_size : int
        Number of documents per block (default 128).
    """

    def __init__(self, block_size: int = 128) -> None:
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        self._block_size = block_size
        self._block_maxes: np.ndarray | None = None  # (n_terms, n_blocks)
        self._n_docs: int = 0
        self._n_terms: int = 0

    def build(self, score_matrix: np.ndarray) -> None:
        """Build block-max index from a dense per-term score matrix.

        Parameters
        ----------
        score_matrix : array of shape (n_terms, n_docs)
            Per-term BM25 contributions for each document.
        """
        score_matrix = np.asarray(score_matrix, dtype=np.float64)
        if score_matrix.ndim != 2:
            raise ValueError(
                f"score_matrix must be 2D (n_terms, n_docs), got {score_matrix.ndim}D"
            )
        n_terms, n_docs = score_matrix.shape
        self._n_terms = n_terms
        self._n_docs = n_docs

        bs = self._block_size
        n_blocks = (n_docs + bs - 1) // bs

        block_maxes = np.empty((n_terms, n_blocks), dtype=np.float64)
        for b in range(n_blocks):
            start = b * bs
            end = min(start + bs, n_docs)
            block_maxes[:, b] = np.max(score_matrix[:, start:end], axis=1)

        self._block_maxes = block_maxes

    def build_sparse(
        self,
        indptr: np.ndarray,
        indices: np.ndarray,
        data: np.ndarray,
        n_docs: int,
    ) -> None:
        """Build block-max index from CSR posting arrays without dense allocation.

        Parameters
        ----------
        indptr : array of shape (n_terms + 1,)
            Posting-list slice pointers per term.
        indices : array of shape (nnz,)
            Document indices in ``[0, n_docs)`` for each posting.
        data : array of shape (nnz,)
            Per-term BM25 score contribution for each posting.
        n_docs : int
            Total number of documents in the corpus.
        """
        if n_docs < 1:
            raise ValueError(f"n_docs must be >= 1, got {n_docs}")
        ptr = np.asarray(indptr, dtype=np.int64).ravel()
        doc_ids = np.asarray(indices, dtype=np.int64).ravel()
        vals = np.asarray(data, dtype=np.float64).ravel()
        if ptr.size < 1:
            raise ValueError("indptr must have length n_terms + 1")
        if doc_ids.shape != vals.shape:
            raise ValueError("indices and data must have matching shapes")
        if doc_ids.size and (int(np.min(doc_ids)) < 0 or int(np.max(doc_ids)) >= n_docs):
            raise ValueError("indices must lie in [0, n_docs)")

        n_terms = int(ptr.size - 1)
        bs = self._block_size
        n_blocks = (n_docs + bs - 1) // bs
        block_maxes = np.zeros((n_terms, n_blocks), dtype=np.float64)

        for term_idx in range(n_terms):
            start, end = int(ptr[term_idx]), int(ptr[term_idx + 1])
            if end <= start:
                continue
            blocks = doc_ids[start:end] // bs
            np.maximum.at(block_maxes[term_idx], blocks, vals[start:end])

        self._n_terms = n_terms
        self._n_docs = int(n_docs)
        self._block_maxes = block_maxes

    def block_upper_bound(self, term_idx: int, block_id: int) -> float:
        """Return the per-term BM25 upper bound for a specific block."""
        if self._block_maxes is None:
            raise RuntimeError("Call build() before block_upper_bound().")
        return float(self._block_maxes[term_idx, block_id])

    def query_block_upper_bound(
        self,
        term_indices: Sequence[int] | np.ndarray,
        block_id: int,
    ) -> float:
        """Sum of per-term BM25 block upper bounds for a multi-term query."""
        if self._block_maxes is None:
            raise RuntimeError("Call build() before query_block_upper_bound().")
        idx = np.asarray(term_indices, dtype=np.int64).ravel()
        if idx.size == 0:
            return 0.0
        return float(np.sum(self._block_maxes[idx, block_id]))

    def bayesian_block_upper_bound(
        self,
        term_idx: int,
        block_id: int,
        transform: BayesianProbabilityTransform | QueryCalibration,
        p_max: float | None = None,
    ) -> float:
        """Bayesian probability upper bound for a block (Theorem 2.10).

        For pruning high-scoring queries where probabilities saturate
        (Theorem 2.10), prefer :meth:`bayesian_block_upper_bound_ranking_score`
        or :meth:`bayesian_block_upper_bound_log_odds`.
        """
        block_max = self.block_upper_bound(term_idx, block_id)
        if isinstance(transform, QueryCalibration):
            bound_lo = transform.upper_bound_ranking_score(
                block_max, document_prior_upper_bound=p_max,
            )
            return float(transform.ceiling / (1.0 + np.exp(-bound_lo)))
        effective_p_max = 0.9 if p_max is None else p_max
        return float(transform.wand_upper_bound(block_max, effective_p_max))

    def bayesian_block_upper_bound_log_odds(
        self,
        term_idx: int,
        block_id: int,
        calibrator: BayesianProbabilityTransform | QueryCalibration,
        p_max: float | None = None,
    ) -> float:
        """Safe posterior log-odds upper bound for a block (Theorem 2.10)."""
        return self._score_to_bound_log_odds(
            self.block_upper_bound(term_idx, block_id), calibrator, p_max,
        )

    def bayesian_block_upper_bound_ranking_score(
        self,
        term_idx: int,
        block_id: int,
        calibrator: BayesianProbabilityTransform | QueryCalibration,
        p_max: float | None = None,
    ) -> float:
        """Safe unsaturated ranking-score upper bound for a block.

        Retains strict ordering even when ``QueryCalibration.ceiling < 1``
        causes posterior log-odds to saturate (Proposition 2.13).
        """
        return self._score_to_bound_ranking_score(
            self.block_upper_bound(term_idx, block_id), calibrator, p_max,
        )

    def query_block_upper_bound_log_odds(
        self,
        term_indices: Sequence[int] | np.ndarray,
        block_id: int,
        calibrator: BayesianProbabilityTransform | QueryCalibration,
        p_max: float | None = None,
    ) -> float:
        """Safe multi-term posterior log-odds upper bound for a block."""
        return self._score_to_bound_log_odds(
            self.query_block_upper_bound(term_indices, block_id), calibrator, p_max,
        )

    def query_block_upper_bound_ranking_score(
        self,
        term_indices: Sequence[int] | np.ndarray,
        block_id: int,
        calibrator: BayesianProbabilityTransform | QueryCalibration,
        p_max: float | None = None,
    ) -> float:
        """Safe multi-term latent ranking-score upper bound for a block."""
        return self._score_to_bound_ranking_score(
            self.query_block_upper_bound(term_indices, block_id), calibrator, p_max,
        )

    @staticmethod
    def _score_to_bound_log_odds(
        score_upper: float,
        calibrator: BayesianProbabilityTransform | QueryCalibration,
        p_max: float | None,
    ) -> float:
        if isinstance(calibrator, QueryCalibration):
            return float(
                calibrator.upper_bound_log_odds(
                    score_upper, document_prior_upper_bound=p_max,
                )
            )
        effective_p_max = 0.9 if p_max is None else p_max
        return float(calibrator.wand_upper_bound_log_odds(score_upper, effective_p_max))

    @staticmethod
    def _score_to_bound_ranking_score(
        score_upper: float,
        calibrator: BayesianProbabilityTransform | QueryCalibration,
        p_max: float | None,
    ) -> float:
        if isinstance(calibrator, QueryCalibration):
            return float(
                calibrator.upper_bound_ranking_score(
                    score_upper, document_prior_upper_bound=p_max,
                )
            )
        effective_p_max = 0.9 if p_max is None else p_max
        return float(calibrator.wand_upper_bound_log_odds(score_upper, effective_p_max))

    @property
    def block_size(self) -> int:
        """Number of documents per block."""
        return self._block_size

    @property
    def n_blocks(self) -> int:
        """Total number of blocks."""
        if self._block_maxes is None:
            raise RuntimeError("Call build() before accessing n_blocks.")
        return self._block_maxes.shape[1]

    @property
    def n_docs(self) -> int:
        """Number of indexed documents."""
        if self._block_maxes is None:
            raise RuntimeError("Call build() before accessing n_docs.")
        return self._n_docs

    @property
    def n_terms(self) -> int:
        """Number of indexed terms."""
        if self._block_maxes is None:
            raise RuntimeError("Call build() before accessing n_terms.")
        return self._n_terms
