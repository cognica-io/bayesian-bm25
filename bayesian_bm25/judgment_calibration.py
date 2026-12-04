#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Judgment-based estimation of relevance ceilings and slopes.

Implements Sections 3.8, 3.9, Remark 3.27, and Section 6.8 of "From Scores
to Evidence":

* :func:`select_judgment_strata` draws without-replacement samples from
  high-, mid-, and low-probability strata under the baseline count model;
* :func:`estimate_ceiling_from_judgments` computes the exact observed
  relevant fraction among sure documents (Remark 3.27) with its
  ``1 / (2 * sqrt(n))`` standard-error bound and explicit handling of empty
  or zero-relevance strata;
* :func:`fit_ceiling_and_slope` fits ``(ceiling, slope)`` by maximum
  likelihood under per-query count constraints ``sum sigmoid = R_q / omega``;
* :func:`fit_standardized_slopes` fits dimensionless per-signal slopes
  ``kappa`` with per-query intercepts profiled out (Proposition 3.22),
  using exact Schur-complement Newton steps in pure NumPy.

The estimated constants target the relevance definition of the supplied
judgments (typically ``judged_relevance``). Neither the scores nor the
count constraint alone can identify them (Propositions 3.13 and 3.26).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from bayesian_bm25.calibration_context import CalibrationContext
from bayesian_bm25.consistency import solve_offset
from bayesian_bm25.count_calibration import ceiling_log_odds
from bayesian_bm25.logistic_population import LogisticPopulation
from bayesian_bm25.probability import sigmoid

DEFAULT_CEILING_GRID = np.array(
    [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    dtype=np.float64,
)
DEFAULT_SLOPE_GRID = np.asarray(2.0 ** (np.arange(-6, 7) / 4.0), dtype=np.float64)


@dataclass(frozen=True)
class JudgmentCalibrationResult:
    """Outcome of estimating ceiling and/or slope from relevance judgments.

    ``available`` is False when the sample cannot support a nondegenerate
    estimate (for example, no sure documents or an empirical ceiling of zero
    under a positive count constraint), rather than silently substituting a
    pseudocount or heuristic floor.
    """

    ceiling: float | None
    slope: float | None
    n_judgments: int
    n_relevant: int
    standard_error: float | None = None
    stratum_counts: tuple[int, ...] = ()
    log_loss: float | None = None
    available: bool = True
    reason: str | None = None
    context: CalibrationContext = field(
        default_factory=lambda: CalibrationContext(
            reference_population="corpus",
            count_source="supplied",
            slope_source="judgments",
            ceiling_source="judgments",
            relevance_target="judged_relevance",
        )
    )


def select_judgment_strata(
    probabilities: np.ndarray,
    *,
    thresholds: Sequence[float] = (0.9, 0.3, 0.03),
    per_stratum: int = 30,
    seed: int | None = None,
) -> dict[str, np.ndarray | list[np.ndarray] | tuple[int, ...]]:
    """Sample document indices from probability strata without replacement.

    With the default ``thresholds=(0.9, 0.3, 0.03)`` and ``per_stratum=30``,
    this reproduces the Section 6.8 judgment budgets: 30 sure documents
    (``p >= 0.9``) and 90 stratified documents across ``[0.9, 1]``,
    ``[0.3, 0.9)``, and ``[0.03, 0.3)``.  When a stratum has fewer than
    ``per_stratum`` available documents, every available document in that
    stratum is returned.
    """
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    if p.size == 0 or not np.all(np.isfinite(p)):
        raise ValueError("probabilities must be non-empty and finite")
    if per_stratum < 1:
        raise ValueError("per_stratum must be >= 1")
    cuts = [float(t) for t in thresholds]
    if not cuts or any(not (0.0 <= t <= 1.0) for t in cuts):
        raise ValueError("thresholds must be non-empty values in [0, 1]")
    if any(cuts[i] <= cuts[i + 1] for i in range(len(cuts) - 1)):
        raise ValueError("thresholds must be strictly decreasing")

    rng = np.random.default_rng(seed)
    strata_available: list[np.ndarray] = []
    strata_sampled: list[np.ndarray] = []
    upper = math.inf
    for lower in cuts:
        mask = (p >= lower) & (p <= 1.0 if math.isinf(upper) else p < upper)
        available = np.flatnonzero(mask)
        strata_available.append(available)
        size = min(int(per_stratum), available.size)
        sampled = (
            np.sort(rng.choice(available, size=size, replace=False))
            if size > 0
            else np.empty(0, dtype=np.int64)
        )
        strata_sampled.append(sampled)
        upper = lower

    combined = (
        np.sort(np.concatenate(strata_sampled))
        if any(s.size > 0 for s in strata_sampled)
        else np.empty(0, dtype=np.int64)
    )
    return {
        "sure": strata_sampled[0],
        "strata": strata_sampled,
        "stratified": combined,
        "available_counts": tuple(int(a.size) for a in strata_available),
        "sampled_counts": tuple(int(s.size) for s in strata_sampled),
    }


def estimate_ceiling_from_judgments(
    labels: np.ndarray,
    *,
    sure_mask: np.ndarray | None = None,
    probabilities: np.ndarray | None = None,
    sure_threshold: float = 0.9,
    context: CalibrationContext | None = None,
) -> JudgmentCalibrationResult:
    """Estimate the relevance ceiling from judged sure documents (Remark 3.27).

    Returns the exact observed relevant fraction among judged documents whose
    baseline posterior meets ``sure_threshold`` (or matches ``sure_mask``),
    with no pseudocount or shrinkage.  The binomial worst-case standard error
    bound is ``1 / (2 * sqrt(n))``.

    If no sure documents are present, or if none of them is judged relevant
    (which makes a positive count constraint infeasible), ``available`` is
    set to False and ``reason`` explains why.
    """
    y = np.asarray(labels, dtype=np.float64).ravel()
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("labels must be binary (0 or 1)")
    if sure_mask is not None and probabilities is not None:
        raise ValueError("pass at most one of sure_mask or probabilities")
    if sure_mask is not None:
        mask = np.asarray(sure_mask, dtype=bool).ravel()
        if mask.shape != y.shape:
            raise ValueError("sure_mask shape must match labels")
        selected = y[mask]
    elif probabilities is not None:
        p = np.asarray(probabilities, dtype=np.float64).ravel()
        if p.shape != y.shape or not np.all(np.isfinite(p)):
            raise ValueError("probabilities must match labels and be finite")
        if not (0.0 < sure_threshold <= 1.0):
            raise ValueError("sure_threshold must lie in (0, 1]")
        selected = y[p >= sure_threshold]
    else:
        selected = y

    resolved_context = (
        CalibrationContext(
            reference_population="corpus",
            count_source="supplied",
            slope_source="convention",
            ceiling_source="sure_judgments",
            relevance_target="judged_relevance",
        )
        if context is None
        else context
    )
    n = int(selected.size)
    if n == 0:
        return JudgmentCalibrationResult(
            ceiling=None,
            slope=1.0,
            n_judgments=0,
            n_relevant=0,
            standard_error=None,
            stratum_counts=(0,),
            available=False,
            reason="no_sure_documents",
            context=resolved_context,
        )

    n_rel = int(np.sum(selected))
    raw = float(n_rel / n)
    se = 1.0 / (2.0 * math.sqrt(n))
    if raw <= 0.0:
        return JudgmentCalibrationResult(
            ceiling=0.0,
            slope=1.0,
            n_judgments=n,
            n_relevant=0,
            standard_error=se,
            stratum_counts=(n,),
            available=False,
            reason="zero_empirical_ceiling",
            context=resolved_context,
        )

    return JudgmentCalibrationResult(
        ceiling=raw,
        slope=1.0,
        n_judgments=n,
        n_relevant=n_rel,
        standard_error=se,
        stratum_counts=(n,),
        available=True,
        reason=None,
        context=resolved_context,
    )


def fit_ceiling_and_slope(
    population_evidences: Sequence[np.ndarray],
    query_indices: np.ndarray,
    doc_indices: np.ndarray,
    labels: np.ndarray,
    expected_relevant: float | Sequence[float],
    *,
    ceilings: np.ndarray | Sequence[float] | None = None,
    slopes: np.ndarray | Sequence[float] | None = None,
    weights: Sequence[np.ndarray | None] | None = None,
    mode: str = "both",
    use_quadrature: bool = True,
    context: CalibrationContext | None = None,
) -> JudgmentCalibrationResult:
    """Fit ``(ceiling, slope)`` by maximum likelihood under count constraints.

    Implements Section 3.9 and Section 6.8: for each candidate pair
    ``(omega, kappa)`` in the grid, solves the per-query count constraint
    ``sum_d w_d * sigmoid(kappa * e_d - c_q) = R_q / omega`` over the full
    reference population of every judged query, then selects the pair that
    minimizes negative log-likelihood on the supplied binary judgments.

    Parameters
    ----------
    population_evidences : sequence of 1D arrays
        Full reference-population pre-offset evidence vector for each query.
    query_indices : 1D integer array
        Query index for each judged observation.
    doc_indices : 1D integer array
        Document position inside ``population_evidences[q]`` for each judgment.
    labels : 1D binary array
        Observed relevance labels (0 or 1) for the judged pairs.
    expected_relevant : float or sequence of float
        Supplied expected relevant count ``R_q`` per query.
    ceilings, slopes : sequence of float or None
        Candidate grid values. Defaults to the 12 ceilings and 13 slopes
        from Section 6.8.
    weights : sequence of array or None
        Optional population multiplicity weights per query.
    mode : str
        ``"both"`` (fit ceiling and slope), ``"ceiling"`` (fix slope=1), or
        ``"slope"`` (fix ceiling=1).
    use_quadrature : bool
        Use :class:`LogisticPopulation` Gaussian quadrature with Cauchy error
        certification for unweighted populations.
    """
    if mode not in ("both", "ceiling", "slope"):
        raise ValueError("mode must be 'both', 'ceiling', or 'slope'")
    n_queries = len(population_evidences)
    if n_queries == 0:
        raise ValueError("population_evidences must not be empty")

    q_idx = np.asarray(query_indices, dtype=np.int64).ravel()
    d_idx = np.asarray(doc_indices, dtype=np.int64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if not (q_idx.shape == d_idx.shape == y.shape):
        raise ValueError("query_indices, doc_indices, and labels must share shape")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("labels must be binary (0 or 1)")

    if np.ndim(expected_relevant) == 0:
        counts = np.full(n_queries, float(expected_relevant), dtype=np.float64)
    else:
        counts = np.asarray(expected_relevant, dtype=np.float64).ravel()
        if counts.shape != (n_queries,):
            raise ValueError("expected_relevant must be a scalar or have one value per query")
    if not np.all(np.isfinite(counts)) or np.any(counts <= 0.0):
        raise ValueError("expected_relevant must be positive and finite")

    ceiling_grid = (
        DEFAULT_CEILING_GRID
        if ceilings is None
        else np.asarray(ceilings, dtype=np.float64).ravel()
    )
    slope_grid = (
        DEFAULT_SLOPE_GRID
        if slopes is None
        else np.asarray(slopes, dtype=np.float64).ravel()
    )
    if mode == "ceiling":
        slope_grid = np.array([1.0], dtype=np.float64)
    elif mode == "slope":
        ceiling_grid = np.array([1.0], dtype=np.float64)

    if ceiling_grid.size == 0 or np.any(~np.isfinite(ceiling_grid)) or np.any(
        (ceiling_grid <= 0.0) | (ceiling_grid > 1.0)
    ):
        raise ValueError("ceilings must be finite values in (0, 1]")
    if slope_grid.size == 0 or np.any(~np.isfinite(slope_grid)) or np.any(slope_grid <= 0.0):
        raise ValueError("slopes must be positive finite values")

    resolved_context = (
        CalibrationContext(
            reference_population="corpus",
            count_source="supplied",
            slope_source="convention" if mode == "ceiling" else "judgments",
            ceiling_source="convention" if mode == "slope" else "judgments",
            relevance_target="judged_relevance",
        )
        if context is None
        else context
    )
    if y.size == 0:
        return JudgmentCalibrationResult(
            ceiling=None,
            slope=None,
            n_judgments=0,
            n_relevant=0,
            available=False,
            reason="no_judgments",
            context=resolved_context,
        )

    if np.any(q_idx < 0) or np.any(q_idx >= n_queries):
        raise ValueError("query_indices out of range")

    pairs = [(float(w), float(k)) for k in slope_grid for w in ceiling_grid]
    pair_losses = np.zeros(len(pairs), dtype=np.float64)
    feasible = np.ones(len(pairs), dtype=bool)
    max_slope = float(np.max(slope_grid))

    # Group observations by query so each query's population is solved once per grid point.
    unique_queries = np.unique(q_idx)
    for qi in unique_queries:
        qi_int = int(qi)
        ev = np.asarray(population_evidences[qi_int], dtype=np.float64).ravel()
        w_pop = None if weights is None else weights[qi_int]
        pop_size = float(ev.size) if w_pop is None else float(np.sum(w_pop))
        mask = q_idx == qi_int
        docs = d_idx[mask]
        if np.any(docs < 0) or np.any(docs >= ev.size):
            raise ValueError(f"doc_indices out of range for query {qi_int}")
        obs_ev = ev[docs]
        obs_y = y[mask]
        r_q = float(counts[qi_int])

        pop_solver = (
            LogisticPopulation(ev, max_slope=max_slope)
            if (use_quadrature and w_pop is None and ev.size > 64)
            else None
        )
        for pi, (omega, kappa) in enumerate(pairs):
            if not feasible[pi]:
                continue
            latent_count = r_q / omega
            if not (0.0 < latent_count < pop_size):
                feasible[pi] = False
                continue
            if pop_solver is not None:
                offset = pop_solver.solve(kappa, latent_count)
            else:
                offset = solve_offset(kappa * ev, latent_count, weights=w_pop)
            logits = np.asarray(
                ceiling_log_odds(kappa * obs_ev - offset, omega), dtype=np.float64,
            )
            losses = np.where(
                obs_y == 1.0, np.logaddexp(0.0, -logits), np.logaddexp(0.0, logits),
            )
            pair_losses[pi] += float(np.sum(losses))

    if not np.any(feasible):
        return JudgmentCalibrationResult(
            ceiling=None,
            slope=None,
            n_judgments=int(y.size),
            n_relevant=int(np.sum(y)),
            available=False,
            reason="infeasible_count_for_grid",
            context=resolved_context,
        )

    feasible_idx = np.flatnonzero(feasible)
    best_idx = int(feasible_idx[int(np.argmin(pair_losses[feasible_idx]))])
    best_ceiling, best_slope = pairs[best_idx]
    return JudgmentCalibrationResult(
        ceiling=best_ceiling,
        slope=best_slope,
        n_judgments=int(y.size),
        n_relevant=int(np.sum(y)),
        log_loss=float(pair_losses[best_idx] / y.size),
        available=True,
        reason=None,
        context=resolved_context,
    )


def fit_standardized_slopes(
    features: Sequence[np.ndarray],
    labels: Sequence[np.ndarray],
    weights: Sequence[np.ndarray | None] | None = None,
    *,
    min_slope: float = 1e-3,
    max_slope: float = 1e3,
    max_iterations: int = 100,
    tolerance: float = 1e-8,
) -> np.ndarray:
    """Fit dimensionless slopes ``kappa`` with per-query intercepts profiled out.

    Maximizes the binary cross-entropy likelihood of
    ``logit P(R=1 | z) = sum_j kappa_j * z_j - c_q`` where each query's
    intercept ``c_q`` satisfies the exact count constraint with its observed
    relevant count (Proposition 3.22).

    Uses pure-NumPy damped Newton steps on the exact Schur-complement Hessian
    of the profiled convex objective (no SciPy dependency).

    Parameters
    ----------
    features : sequence of arrays of shape ``(m_q, n_signals)`` or ``(m_q,)``
        Per-query standardized feature matrices.
    labels : sequence of 1D binary arrays
        Per-query binary relevance labels.
    weights : sequence of 1D weight arrays or None
        Optional population multiplicity weights per query (for example,
        candidates with weight 1 plus a weighted tail sample).
    min_slope, max_slope : float
        Positive bounds on the fitted slopes.
    max_iterations : int
        Maximum Newton iterations.
    tolerance : float
        Convergence threshold on projected gradient and step size.

    Returns
    -------
    ndarray of shape ``(n_signals,)``
        Fitted positive dimensionless slopes.
    """
    if len(features) == 0 or len(features) != len(labels):
        raise ValueError("features and labels must be non-empty sequences of equal length")
    if weights is not None and len(weights) != len(features):
        raise ValueError("weights must have the same length as features")
    if not (0.0 < min_slope < max_slope) or not (
        math.isfinite(min_slope) and math.isfinite(max_slope)
    ):
        raise ValueError("require 0 < min_slope < max_slope < inf")

    parsed_x: list[np.ndarray] = []
    parsed_y: list[np.ndarray] = []
    parsed_w: list[np.ndarray] = []
    observed_counts: list[float] = []
    n_signals: int | None = None

    for idx, (raw_x, raw_y) in enumerate(zip(features, labels, strict=True)):
        x = np.asarray(raw_x, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, np.newaxis]
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError(f"features[{idx}] must be a non-empty 1D or 2D array")
        if n_signals is None:
            n_signals = x.shape[1]
        elif x.shape[1] != n_signals:
            raise ValueError("all feature matrices must have the same number of signals")

        y = np.asarray(raw_y, dtype=np.float64).ravel()
        if y.shape != (x.shape[0],) or not np.all((y == 0.0) | (y == 1.0)):
            raise ValueError(f"labels[{idx}] must be binary and match features[{idx}] rows")

        raw_w = None if weights is None else weights[idx]
        if raw_w is None:
            w = np.ones(x.shape[0], dtype=np.float64)
        else:
            w = np.asarray(raw_w, dtype=np.float64).ravel()
            if w.shape != (x.shape[0],) or np.any(w < 0.0) or not np.all(np.isfinite(w)):
                raise ValueError(f"weights[{idx}] must be finite non-negative matching rows")

        obs = float(np.dot(w, y))
        total = float(np.sum(w))
        if 0.0 < obs < total:
            parsed_x.append(x)
            parsed_y.append(y)
            parsed_w.append(w)
            observed_counts.append(obs)

    if not parsed_x or n_signals is None:
        raise ValueError("at least one query must have both relevant and non-relevant documents")

    total_obs = float(sum(observed_counts))

    def eval_profile(kappa: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        loss = 0.0
        grad = np.zeros(n_signals, dtype=np.float64)
        hess = np.zeros((n_signals, n_signals), dtype=np.float64)
        for x, y, w, obs in zip(parsed_x, parsed_y, parsed_w, observed_counts, strict=True):
            g = x @ kappa
            c = solve_offset(g, obs, weights=w)
            lo = g - c
            loss += float(np.dot(w, np.logaddexp(0.0, lo) - y * lo))
            p = np.asarray(sigmoid(lo), dtype=np.float64)
            grad += (w * (p - y)) @ x
            curv = w * p * (1.0 - p)
            curv_sum = float(np.sum(curv))
            if curv_sum > 1e-30:
                mean_x = (curv @ x) / curv_sum
                centered = x - mean_x[np.newaxis, :]
                hess += (centered * curv[:, np.newaxis]).T @ centered
        return loss / total_obs, grad / total_obs, hess / total_obs

    # Optimize in log-kappa coordinates so positivity and bounds stay smooth.
    log_lo = math.log(min_slope)
    log_hi = math.log(max_slope)
    theta = np.zeros(n_signals, dtype=np.float64)
    kappa = np.clip(np.exp(theta), min_slope, max_slope)
    theta = np.log(kappa)
    current_loss, grad_k, hess_k = eval_profile(kappa)

    for _ in range(max_iterations):
        # Chain rule to theta = log(kappa):
        #   g_theta = kappa * grad_k
        #   H_theta = diag(kappa) @ hess_k @ diag(kappa) + diag(g_theta)
        # Keep PSD Gauss-Newton / Schur part for reliable descent direction.
        grad_t = kappa * grad_k
        proj_grad = grad_t.copy()
        proj_grad[(theta <= log_lo + 1e-12) & (grad_t > 0.0)] = 0.0
        proj_grad[(theta >= log_hi - 1e-12) & (grad_t < 0.0)] = 0.0
        if float(np.max(np.abs(proj_grad))) < tolerance:
            break

        hess_t = (hess_k * np.outer(kappa, kappa)) + np.diag(np.maximum(grad_t, 0.0) + 1e-8)
        try:
            direction = -np.linalg.solve(hess_t, grad_t)
        except np.linalg.LinAlgError:
            direction = -grad_t

        if float(np.dot(grad_t, direction)) >= 0.0:
            direction = -grad_t

        step = 1.0
        accepted = False
        while step >= 1e-12:
            cand_theta = np.clip(theta + step * direction, log_lo, log_hi)
            actual_delta = cand_theta - theta
            if float(np.max(np.abs(actual_delta))) < 1e-15:
                break
            cand_kappa = np.exp(cand_theta)
            cand_loss, cand_grad, cand_hess = eval_profile(cand_kappa)
            if cand_loss <= current_loss + 1e-4 * float(np.dot(grad_t, actual_delta)):
                theta = cand_theta
                kappa = cand_kappa
                current_loss, grad_k, hess_k = cand_loss, cand_grad, cand_hess
                accepted = True
                if float(np.max(np.abs(actual_delta))) < tolerance:
                    return kappa
                break
            step *= 0.5
        if not accepted:
            break

    return kappa
