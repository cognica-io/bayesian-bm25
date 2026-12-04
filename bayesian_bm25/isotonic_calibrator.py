#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Non-parametric monotone score calibration."""

from __future__ import annotations

import numpy as np

from bayesian_bm25.calibration import _pool_adjacent_violators
from bayesian_bm25.probability import _clamp_probability, logit


class IsotonicCalibrator:
    """Non-parametric monotone calibration via PAVA (numpy-only).

    The Pool Adjacent Violators Algorithm produces a monotonically
    non-decreasing mapping from scores to probabilities.  Tied scores are
    aggregated before PAVA so the fit is invariant to sample order.  At
    inference time, vectorized piecewise linear interpolation maps new
    scores to calibrated probabilities or log-odds.
    """

    def __init__(self) -> None:
        self._x: np.ndarray | None = None  # sorted score breakpoints
        self._y: np.ndarray | None = None  # corresponding calibrated values

    def fit(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
    ) -> None:
        """Fit isotonic regression via PAVA.

        Parameters
        ----------
        scores : array
            Raw model scores.
        labels : array
            Binary relevance labels (0 or 1).
        sample_weight : array or None
            Optional positive weight per observation.
        """
        scores_arr = np.asarray(scores, dtype=np.float64).ravel()
        labels_arr = np.asarray(labels, dtype=np.float64).ravel()
        if scores_arr.shape != labels_arr.shape:
            raise ValueError(
                f"scores shape {scores_arr.shape} does not match labels shape {labels_arr.shape}"
            )
        if scores_arr.size == 0:
            raise ValueError("scores must not be empty")
        if sample_weight is None:
            weights_arr = np.ones_like(scores_arr)
        else:
            weights_arr = np.asarray(sample_weight, dtype=np.float64).ravel()
            if weights_arr.shape != scores_arr.shape or np.any(weights_arr <= 0.0):
                raise ValueError("sample_weight must match scores and be positive")

        # Aggregate tied scores so the fit does not depend on input order.
        unique_x, inverse = np.unique(scores_arr, return_inverse=True)
        group_weights = np.bincount(inverse, weights=weights_arr)
        group_means = np.bincount(inverse, weights=weights_arr * labels_arr) / group_weights

        # PAVA: merge adjacent blocks that violate monotonicity.
        block_means, block_lengths = _pool_adjacent_violators(group_means, group_weights)

        # Breakpoints: weighted mean score and mean label of each block.
        block_starts = np.concatenate(([0], np.cumsum(block_lengths)[:-1]))
        block_x_sums = np.add.reduceat(unique_x * group_weights, block_starts)
        block_w_sums = np.add.reduceat(group_weights, block_starts)
        self._x = block_x_sums / block_w_sums
        self._y = block_means

    def calibrate(self, scores: np.ndarray | float) -> np.ndarray | float:
        """Apply isotonic calibration via vectorized linear interpolation.

        Parameters
        ----------
        scores : float or array
            Raw model scores.

        Returns
        -------
        Calibrated probabilities in (0, 1).
        """
        if self._x is None or self._y is None:
            raise RuntimeError("Call fit() before calibrate().")

        scores_arr = np.asarray(scores, dtype=np.float64)
        scalar = scores_arr.ndim == 0
        interpolated = np.interp(np.atleast_1d(scores_arr), self._x, self._y)
        result = _clamp_probability(interpolated)
        return float(result[0]) if scalar else result.reshape(scores_arr.shape)

    def log_odds(self, scores: np.ndarray | float) -> np.ndarray | float:
        """Calibrated log-odds: ``logit(calibrate(scores))``."""
        return logit(self.calibrate(scores))

    def __call__(self, scores: np.ndarray | float) -> np.ndarray | float:
        return self.calibrate(scores)
