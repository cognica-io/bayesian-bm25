#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Index-derived query background and local density statistics (Section 3.4).

Implements index-agnostic pure-NumPy helpers for ANN vector indexes:

* **IVF (Proposition 3.4)**: :func:`ivf_query_background_moments` composes
  a query's full-corpus cosine-distance mean and standard deviation from
  per-cell centroid sums ``A_c = sum a_x``, squared sums ``B_c = sum a_x^2``,
  centroid similarities ``s_c``, optional cross-term inner products
  ``<q, w_c> = sqrt(1 - s_c^2) * C_c(q)``, and probed-cell candidate scores
  in ``O(n_cells + n_probed_candidates)`` time.
* **HNSW / graph indexes**: :func:`hnsw_trajectory_density_sample`,
  :func:`hnsw_edge_background_moments`, and :func:`hnsw_local_density_prior`
  extract local density priors and search-trajectory samples from graph
  edge distances and visited-node trajectories.
"""

from __future__ import annotations

import math

import numpy as np

from bayesian_bm25.probability import sigmoid

_EPSILON = 1e-12


def ivf_query_background_moments(
    centroid_scores: np.ndarray,
    cell_populations: np.ndarray,
    cell_cosine_sums: np.ndarray,
    cell_cosine_square_sums: np.ndarray,
    probed_cell_ids: np.ndarray,
    candidate_scores: np.ndarray,
    candidate_cell_ids: np.ndarray,
    candidate_member_cosines: np.ndarray,
    *,
    excluded_unprobed_scores: np.ndarray | None = None,
    cell_cross_dots: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compose a query's corpus cosine-distance moments from IVF cell stats.

    Implements Proposition 3.4 of "From Scores to Evidence": when each unit
    centroid ``c`` is the exact normalized mean of its members,

        sum_{x in c} <q, x>   = s_c * A_c
        sum_{x in c} <q, x>^2 = s_c^2 * B_c + (1 - s_c^2) * T_c(q)
                                + 2 * s_c * sqrt(1 - s_c^2) * C_c(q)

    where ``A_c = sum_{x in c} a_x``, ``B_c = sum_{x in c} a_x^2``,
    ``T_c(q) / (N_c - B_c)`` (the reciprocal effective dimension) is
    estimated from the probed cells whose exact similarities are already
    computed during search, and
    ``sqrt(1 - s_c^2) * C_c(q) = <q, sum_{x in c} a_x (x - a_x c)>``.
    When ``cell_cross_dots`` is omitted, ``C_c(q)`` is neglected as in
    Section 3.4. Probed cells always contribute their exact observed
    similarities.

    Parameters
    ----------
    centroid_scores : array of shape (n_cells,)
        Cosine similarities ``s_c = <q, c>`` between the query and each
        unit cell centroid.
    cell_populations : array of shape (n_cells,)
        Number of indexed documents ``N_c`` in each cell.
    cell_cosine_sums : array of shape (n_cells,)
        Per-cell sum ``A_c = sum_{x in c} <x, c>``.
    cell_cosine_square_sums : array of shape (n_cells,)
        Per-cell sum of squares ``B_c = sum_{x in c} <x, c>^2``.
    probed_cell_ids : integer array
        Indices of the cells probed during search.
    candidate_scores : 1D array
        Observed cosine similarities ``<q, x>`` for documents in the probed
        cells (after any query-document exclusions).
    candidate_cell_ids : 1D integer array
        Cell index for each document in ``candidate_scores``.
    candidate_member_cosines : 1D array
        Member-to-centroid cosine ``<x, c>`` for each document in
        ``candidate_scores``.
    excluded_unprobed_scores : 1D array or None
        Exact cosine similarities of any excluded documents (such as a copy
        of the query) residing in unprobed cells, subtracted from the first
        and second moment totals.
    cell_cross_dots : array of shape (n_cells,) or None
        Optional inner products ``<q, w_c>`` where
        ``w_c = sum_{x in c} a_x (x - a_x c)``, supplying the exact
        cross-term ``2 * s_c * <q, w_c> = 2 * s_c * sqrt(1 - s_c^2) * C_c(q)``
        of Proposition 3.4 for unprobed cells.

    Returns
    -------
    (mean_distance, std_distance)
        Estimated mean and standard deviation of cosine distance
        ``1 - <q, x>`` across the corpus.
    """
    c_scores = np.asarray(centroid_scores, dtype=np.float64).ravel()
    pops = np.asarray(cell_populations, dtype=np.float64).ravel()
    a_sums = np.asarray(cell_cosine_sums, dtype=np.float64).ravel()
    b_sums = np.asarray(cell_cosine_square_sums, dtype=np.float64).ravel()
    n_cells = c_scores.size
    if not (pops.size == a_sums.size == b_sums.size == n_cells) or n_cells == 0:
        raise ValueError("cell arrays must be non-empty and share length n_cells")
    if not (
        np.all(np.isfinite(c_scores))
        and np.all(np.isfinite(pops))
        and np.all(np.isfinite(a_sums))
        and np.all(np.isfinite(b_sums))
    ):
        raise ValueError("cell arrays must be finite")

    scores = np.asarray(candidate_scores, dtype=np.float64).ravel()
    cells = np.asarray(candidate_cell_ids, dtype=np.int64).ravel()
    member_cos = np.asarray(candidate_member_cosines, dtype=np.float64).ravel()
    if not (scores.shape == cells.shape == member_cos.shape):
        raise ValueError("candidate arrays must have matching shapes")

    probed_ids = np.asarray(probed_cell_ids, dtype=np.int64).ravel()
    if probed_ids.size and (int(np.min(probed_ids)) < 0 or int(np.max(probed_ids)) >= n_cells):
        raise ValueError("probed_cell_ids out of range")
    if cells.size and (int(np.min(cells)) < 0 or int(np.max(cells)) >= n_cells):
        raise ValueError("candidate_cell_ids out of range")

    probed = np.zeros(n_cells, dtype=bool)
    probed[probed_ids] = True
    unprobed = ~probed

    orthogonal_scale = 0.0
    if scores.size > 0:
        predicted = c_scores[cells] * member_cos
        orthogonal = (1.0 - member_cos * member_cos) * (1.0 - c_scores[cells] ** 2)
        denominator = float(np.sum(orthogonal))
        if denominator > _EPSILON:
            orthogonal_scale = float(np.sum((scores - predicted) ** 2)) / denominator

    s = c_scores[unprobed]
    first = float(np.sum(scores)) + float(np.sum(s * a_sums[unprobed]))
    second = float(np.sum(scores * scores)) + float(
        np.sum(
            s * s * b_sums[unprobed]
            + orthogonal_scale * (1.0 - s * s) * (pops[unprobed] - b_sums[unprobed])
        )
    )
    if cell_cross_dots is not None:
        cross = np.asarray(cell_cross_dots, dtype=np.float64).ravel()
        if cross.size != n_cells or not np.all(np.isfinite(cross)):
            raise ValueError("cell_cross_dots must be finite and have length n_cells")
        second += 2.0 * float(np.sum(s * cross[unprobed]))
    n_total = float(scores.size) + float(np.sum(pops[unprobed]))

    if excluded_unprobed_scores is not None:
        excl = np.asarray(excluded_unprobed_scores, dtype=np.float64).ravel()
        if excl.size > 0:
            if not np.all(np.isfinite(excl)):
                raise ValueError("excluded_unprobed_scores must be finite")
            first -= float(np.sum(excl))
            second -= float(np.sum(excl * excl))
            n_total -= float(excl.size)

    if n_total <= 0.0:
        return 1.0, _EPSILON

    mean_similarity = first / n_total
    variance = max(second / n_total - mean_similarity * mean_similarity, 0.0)
    return 1.0 - mean_similarity, max(math.sqrt(variance), _EPSILON)


def hnsw_trajectory_density_sample(
    visited_distances: np.ndarray,
    *,
    terminal_fraction: float = 0.25,
    min_samples: int = 5,
    duplicate_threshold: float | None = None,
) -> np.ndarray:
    """Extract local neighborhood distances from an HNSW search trajectory.

    In an HNSW search (Section 5.5), upper-layer hops and outer beam edges
    visit distant nodes while the converged search concentrates in the
    query's local neighborhood. Retaining the closest ``terminal_fraction``
    of visited distances (excluding exact/near query copies below
    ``duplicate_threshold`` per Section 3.2) yields a local sample for
    ``VectorProbabilityTransform``.
    """
    d = np.asarray(visited_distances, dtype=np.float64).ravel()
    if d.size == 0 or not np.all(np.isfinite(d)) or np.any(d < 0.0):
        raise ValueError("visited_distances must be non-empty, finite, and non-negative")
    if not math.isfinite(terminal_fraction) or not (0.0 < terminal_fraction <= 1.0):
        raise ValueError("terminal_fraction must lie in (0, 1]")
    if min_samples < 1:
        raise ValueError("min_samples must be >= 1")

    if duplicate_threshold is not None:
        d = d[d > duplicate_threshold]
        if d.size == 0:
            return np.empty(0, dtype=np.float64)

    keep = min(d.size, max(int(min_samples), int(math.ceil(d.size * terminal_fraction))))
    return np.sort(d)[:keep].copy()


def hnsw_edge_background_moments(
    edge_distances: np.ndarray,
    *,
    query_distances: np.ndarray | None = None,
    query_weight: float = 0.5,
) -> tuple[float, float]:
    """Estimate background distance moments from HNSW graph edge statistics.

    Uses graph edge distances (optionally blended with early-trajectory
    query-to-node distances, which reflect the query's own corpus distance
    distribution rather than intra-neighborhood edge lengths alone).
    """
    edges = np.asarray(edge_distances, dtype=np.float64).ravel()
    if edges.size == 0 or not np.all(np.isfinite(edges)) or np.any(edges < 0.0):
        raise ValueError("edge_distances must be non-empty, finite, and non-negative")
    if not math.isfinite(query_weight) or not (0.0 <= query_weight <= 1.0):
        raise ValueError("query_weight must lie in [0, 1]")

    edge_mean = float(np.mean(edges))
    edge_var = float(np.var(edges))

    if query_distances is None:
        return edge_mean, max(math.sqrt(edge_var), _EPSILON)

    qd = np.asarray(query_distances, dtype=np.float64).ravel()
    if qd.size == 0 or not np.all(np.isfinite(qd)) or np.any(qd < 0.0):
        raise ValueError("query_distances must be non-empty, finite, and non-negative")
    q_mean = float(np.mean(qd))
    q_var = float(np.var(qd))

    mean = (1.0 - query_weight) * edge_mean + query_weight * q_mean
    # Law of total variance for the mixture of the two distance distributions.
    var = (
        (1.0 - query_weight) * (edge_var + (edge_mean - mean) ** 2)
        + query_weight * (q_var + (q_mean - mean) ** 2)
    )
    return float(mean), max(math.sqrt(max(var, 0.0)), _EPSILON)


def hnsw_local_density_prior(
    local_edge_distance: float | np.ndarray,
    global_median_edge: float,
    *,
    gamma: float = 1.0,
) -> float | np.ndarray:
    """Graph-edge sparsity prior for HNSW nodes (Section 5.5).

        prior = sigmoid(gamma * (local_edge_distance / global_median_edge - 1))

    Nodes whose incident graph edges are longer than the corpus median sit
    in sparser regions of the embedding space and receive a prior above 1/2,
    matching the sign convention of :func:`knn_density_prior`.
    """
    d = np.asarray(local_edge_distance, dtype=np.float64)
    if not np.all(np.isfinite(d)) or np.any(d < 0.0):
        raise ValueError("local_edge_distance must be finite and non-negative")
    if not math.isfinite(global_median_edge) or global_median_edge <= 0.0:
        raise ValueError("global_median_edge must be positive and finite")
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("gamma must be positive and finite")
    ratio = d / global_median_edge - 1.0
    result = sigmoid(gamma * ratio)
    return float(result) if np.ndim(result) == 0 else result
