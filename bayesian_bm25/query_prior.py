#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Application-supplied query priors and unanswerable-query gating.

Implements the engine-application responsibility boundary discussed in
Section 6.10 #1 and Section 8 of "From Scores to Evidence":

* A retrieval engine supplies score distributions, reference-population
  statistics, and count-constrained structural maps.
* An application (via :class:`QueryPriorProvider`) supplies or estimates
  per-query expected relevant counts ``R_q``, discriminability slopes
  ``kappa``, relevance ceilings ``omega``, and answerability probability
  ``P(answerable | q)`` from query intent, session feedback, or domain
  metadata.

Separating ``answerable_probability`` from the conditional relevant count
handles unanswerable queries (``P(answerable | q) = 0`` or small, as in the
corpus quarters of Table 22) cleanly without breaking the nondegenerate
count solver (``0 < R_q < ceiling * N``) on the conditional event.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from bayesian_bm25.calibration_context import CalibrationContext
from bayesian_bm25.count_calibration import ceiling_log_odds
from bayesian_bm25.probability import sigmoid


@dataclass(frozen=True)
class QueryPrior:
    """Application-supplied prior parameters for a single query.

    Attributes
    ----------
    expected_relevant : float
        Expected number of relevant documents conditioned on the query
        being answerable by the collection (must be > 0).
    answerable_probability : float
        Prior probability ``gamma_q in [0, 1]`` that the collection
        contains at least one relevant document for this query. Setting
        ``0.0`` represents an unanswerable query with zero unconditional
        relevance probabilities.
    kappa : float or None
        Optional dimensionless slope override.
    ceiling : float or None
        Optional relevance ceiling override in ``(0, 1]``.
    context : CalibrationContext
        Provenance metadata describing where these values originated.
    """

    expected_relevant: float
    answerable_probability: float = 1.0
    kappa: float | None = None
    ceiling: float | None = None
    context: CalibrationContext = field(
        default_factory=lambda: CalibrationContext(
            reference_population="corpus",
            count_source="supplied",
            slope_source="convention",
            ceiling_source="convention",
            relevance_target="judged_relevance",
        )
    )

    def __post_init__(self) -> None:
        if not math.isfinite(self.expected_relevant) or self.expected_relevant <= 0.0:
            raise ValueError("expected_relevant must be positive and finite")
        if not math.isfinite(self.answerable_probability) or not (
            0.0 <= self.answerable_probability <= 1.0
        ):
            raise ValueError("answerable_probability must be finite and in [0, 1]")
        if self.kappa is not None and (not math.isfinite(self.kappa) or self.kappa <= 0.0):
            raise ValueError("kappa must be positive and finite when supplied")
        if self.ceiling is not None and (
            not math.isfinite(self.ceiling) or not (0.0 < self.ceiling <= 1.0)
        ):
            raise ValueError("ceiling must be finite and in (0, 1] when supplied")
        if not isinstance(self.context, CalibrationContext):
            raise ValueError("context must be a CalibrationContext")

    @property
    def unconditional_expected_relevant(self) -> float:
        """Expected relevant count including the probability of no answer."""
        return self.answerable_probability * self.expected_relevant


@runtime_checkable
class QueryPriorProvider(Protocol):
    """Protocol for application-layer query prior estimators (Section 8)."""

    def prior_for_query(self, query: Any, *, population_size: float) -> QueryPrior:
        """Return a :class:`QueryPrior` for ``query`` over ``population_size``."""


class ConstantQueryPriorProvider:
    """Fixed query prior provider for baselines and conventions."""

    def __init__(self, prior: QueryPrior) -> None:
        if not isinstance(prior, QueryPrior):
            raise ValueError("prior must be a QueryPrior")
        self._prior = prior

    def prior_for_query(self, query: Any, *, population_size: float) -> QueryPrior:
        del query
        cap = 1.0 if self._prior.ceiling is None else self._prior.ceiling
        if self._prior.expected_relevant >= cap * population_size:
            raise ValueError(
                "expected_relevant must be smaller than ceiling * population_size"
            )
        return self._prior


def apply_answerability_gate(
    values: np.ndarray | float,
    answerable_probability: float,
    *,
    from_log_odds: bool = False,
    return_log_odds: bool = False,
) -> np.ndarray | float:
    """Gate conditional relevance predictions by ``P(answerable | q)``.

    Given conditional relevance probabilities ``P(R_d=1 | s_d, A=1)`` (or
    their log-odds when ``from_log_odds=True``) and query answerability
    ``gamma_q in [0, 1]``, computes the unconditional relevance probability

        P(R_d=1 | s_d) = gamma_q * P(R_d=1 | s_d, A=1)

    or its exact log-odds ``log(gamma_q) - logaddexp(log(1 - gamma_q), -x)``
    without probability clamping. When ``gamma_q == 0.0``, returns ``0.0``
    (or ``-inf`` in log-odds).
    """
    gamma = float(answerable_probability)
    if not math.isfinite(gamma) or not (0.0 <= gamma <= 1.0):
        raise ValueError("answerable_probability must be finite and in [0, 1]")

    arr = np.asarray(values, dtype=np.float64)
    scalar = arr.ndim == 0

    if gamma == 0.0:
        out = np.full(arr.shape, -math.inf if return_log_odds else 0.0, dtype=np.float64)
        return float(out) if scalar else out

    if from_log_odds:
        if return_log_odds:
            return ceiling_log_odds(arr, gamma)
        out = gamma * np.asarray(sigmoid(arr), dtype=np.float64)
        return float(out) if scalar else out

    if np.any(~np.isfinite(arr)) or np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("probabilities must be finite and in [0, 1]")
    gated = gamma * arr
    if not return_log_odds:
        return float(gated) if scalar else gated
    with np.errstate(divide="ignore"):
        out = np.log(gated) - np.log1p(-gated)
    return float(out) if scalar else out
