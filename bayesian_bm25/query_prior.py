#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Application-supplied query priors and unanswerable-query gating.

Implements the engine-application responsibility boundary discussed in
Remark 2.7, Proposition 2.13(ii), and Section 6.2 of "From Scores to
Evidence":

* A retrieval engine supplies score distributions, reference-population
  statistics, and count-constrained structural maps.
* An application (via :class:`QueryPriorProvider`) supplies or estimates
  per-query relevance priors, discriminability slopes ``kappa``, relevance
  ceilings ``omega``, and answerability probability ``P(answerable | q)``
  from query intent, session feedback, or domain metadata.
* Because expected count ``R_q`` is extensive whereas ``kappa`` and
  ``omega`` are intensive (Proposition 2.13(ii), Section 6.2),
  :class:`QueryPrior` explicitly distinguishes fixed-cardinality priors
  (:meth:`QueryPrior.from_count`, such as unique-entity lookups) from
  intensive prevalence rates (:meth:`QueryPrior.from_prevalence`) that
  rescale to the filtered scan size ``N_q`` via ``R_q = prevalence * N_q``.

Separating ``answerable_probability`` from the conditional relevant count
handles unanswerable queries cleanly and avoids the mass-sharing top-1
inversion of Remark 2.7 without breaking the nondegenerate count solver
(``0 < R_q < ceiling * N_q``) on the conditional event.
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

    Specify either a fixed-cardinality ``expected_relevant`` (extensive
    count held constant across populations, e.g. a unique-entity lookup)
    or an intensive ``prevalence`` rate in ``(0, 1)`` rescaled to the
    filtered reference population size ``N_q`` as ``R_q = prevalence * N_q``
    (Section 6.2, Proposition 2.13(ii)).

    Attributes
    ----------
    expected_relevant : float or None
        Expected number of relevant documents conditioned on the query
        being answerable (must be > 0 when supplied). Mutually exclusive
        with ``prevalence``.
    answerable_probability : float
        Prior probability ``gamma_q in [0, 1]`` that the collection
        contains at least one relevant document for this query. Setting
        ``0.0`` represents an unanswerable query with zero unconditional
        relevance probabilities.
    kappa : float or None
        Optional intensive dimensionless slope override.
    ceiling : float or None
        Optional intensive relevance ceiling override in ``(0, 1]``.
    context : CalibrationContext
        Provenance metadata describing where these values originated.
    prevalence : float or None
        Intensive conditional prevalence rate ``pi_q in (0, 1)`` to be
        rescaled by ``population_size``. Mutually exclusive with
        ``expected_relevant``.
    """

    expected_relevant: float | None = None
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
    prevalence: float | None = None

    def __post_init__(self) -> None:
        has_count = self.expected_relevant is not None
        has_prev = self.prevalence is not None
        if has_count == has_prev:
            raise ValueError(
                "specify exactly one of expected_relevant (fixed cardinality) "
                "or prevalence (intensive rate)"
            )
        if has_count and (
            not math.isfinite(self.expected_relevant) or self.expected_relevant <= 0.0
        ):
            raise ValueError("expected_relevant must be positive and finite")
        if has_prev and (
            not math.isfinite(self.prevalence) or not (0.0 < self.prevalence < 1.0)
        ):
            raise ValueError("prevalence must be finite and strictly in (0, 1)")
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
        if has_prev and self.ceiling is not None and self.prevalence >= self.ceiling:
            raise ValueError("prevalence must be strictly smaller than ceiling")
        if not isinstance(self.context, CalibrationContext):
            raise ValueError("context must be a CalibrationContext")

    @classmethod
    def from_count(
        cls,
        expected_relevant: float,
        *,
        answerable_probability: float = 1.0,
        kappa: float | None = None,
        ceiling: float | None = None,
        context: CalibrationContext | None = None,
    ) -> QueryPrior:
        """Create a fixed-cardinality prior (e.g., unique-entity lookup)."""
        kwargs: dict[str, Any] = {
            "expected_relevant": float(expected_relevant),
            "answerable_probability": float(answerable_probability),
            "kappa": kappa,
            "ceiling": ceiling,
        }
        if context is not None:
            kwargs["context"] = context
        return cls(**kwargs)

    @classmethod
    def from_prevalence(
        cls,
        prevalence: float,
        *,
        answerable_probability: float = 1.0,
        kappa: float | None = None,
        ceiling: float | None = None,
        context: CalibrationContext | None = None,
    ) -> QueryPrior:
        """Create an intensive prevalence prior rescaled to filtered scan size ``N_q``."""
        kwargs: dict[str, Any] = {
            "expected_relevant": None,
            "prevalence": float(prevalence),
            "answerable_probability": float(answerable_probability),
            "kappa": kappa,
            "ceiling": ceiling,
        }
        if context is not None:
            kwargs["context"] = context
        return cls(**kwargs)

    @property
    def is_prevalence(self) -> bool:
        """True when this prior specifies an intensive prevalence rate."""
        return self.prevalence is not None

    def resolve_expected_relevant(self, population_size: float) -> float:
        """Resolve the conditional expected count ``R_q`` for ``population_size``."""
        n = float(population_size)
        if not math.isfinite(n) or n <= 0.0:
            raise ValueError("population_size must be positive and finite")
        cap = 1.0 if self.ceiling is None else self.ceiling
        count = (
            self.prevalence * n
            if self.prevalence is not None
            else float(self.expected_relevant)
        )
        if not (0.0 < count < cap * n):
            raise ValueError(
                f"resolved expected_relevant ({count:g}) must lie strictly between "
                f"0 and ceiling * population_size ({cap * n:g})"
            )
        return count

    def resolve_for_population(self, population_size: float) -> QueryPrior:
        """Return a concrete count-resolved ``QueryPrior`` for ``population_size``."""
        count = self.resolve_expected_relevant(population_size)
        if not self.is_prevalence:
            return self
        return QueryPrior(
            expected_relevant=count,
            answerable_probability=self.answerable_probability,
            kappa=self.kappa,
            ceiling=self.ceiling,
            context=self.context,
        )

    @property
    def unconditional_expected_relevant(self) -> float:
        """Expected relevant count including the probability of no answer."""
        if self.expected_relevant is None:
            raise ValueError(
                "prevalence-based QueryPrior requires resolve_for_population(population_size) "
                "before reading unconditional_expected_relevant"
            )
        return self.answerable_probability * self.expected_relevant


@runtime_checkable
class QueryPriorProvider(Protocol):
    """Protocol for application-layer query prior estimators (Section 6.2)."""

    def prior_for_query(self, query: Any, *, population_size: float) -> QueryPrior:
        """Return a concrete :class:`QueryPrior` for ``query`` over ``population_size``."""


class ConstantQueryPriorProvider:
    """Fixed query prior provider supporting count or prevalence priors.

    When initialized with a prevalence-based :class:`QueryPrior`, rescales
    ``expected_relevant = prevalence * population_size`` for every filtered
    population while keeping intensive ``kappa`` and ``ceiling`` fixed
    (Proposition 2.13(ii), Section 6.2).
    """

    def __init__(self, prior: QueryPrior) -> None:
        if not isinstance(prior, QueryPrior):
            raise ValueError("prior must be a QueryPrior")
        self._prior = prior

    def prior_for_query(self, query: Any, *, population_size: float) -> QueryPrior:
        del query
        return self._prior.resolve_for_population(population_size)


class PrevalenceQueryPriorProvider(ConstantQueryPriorProvider):
    """Intensive prevalence prior provider rescaled to filtered scan size ``N_q``."""

    def __init__(
        self,
        prevalence: float,
        *,
        answerable_probability: float = 1.0,
        kappa: float | None = None,
        ceiling: float | None = None,
        context: CalibrationContext | None = None,
    ) -> None:
        super().__init__(
            QueryPrior.from_prevalence(
                prevalence,
                answerable_probability=answerable_probability,
                kappa=kappa,
                ceiling=ceiling,
                context=context,
            )
        )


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
