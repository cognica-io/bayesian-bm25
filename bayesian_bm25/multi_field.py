#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Multi-field BM25 scorer with Bayesian probability fusion.

Manages per-field ``BayesianBM25Scorer`` instances. Query mode pools
prior-free field evidence and solves one final corpus count and ceiling.
Corpus mode retains the earlier posterior opinion pool for comparison.
"""

from __future__ import annotations

import numpy as np

from bayesian_bm25.calibration_context import CalibrationContext
from bayesian_bm25.count_calibration import CountCalibration, calibrate_count
from bayesian_bm25.fusion import (
    _resolve_alpha,
    confidence_exponent,
    evidence_correlation,
    log_odds_fusion,
)
from bayesian_bm25.probability import _EPSILON, logit, sigmoid
from bayesian_bm25.retrieval_result import RetrievalResult
from bayesian_bm25.scorer import BayesianBM25Scorer

_VALID_ALPHA_VALUES = (float, int, str, type(None))


class MultiFieldScorer:
    """Multi-field BM25 scorer that fuses per-field Bayesian probabilities.

    Parameters
    ----------
    fields : list of str
        Ordered list of field names (e.g., ``["title", "body"]``).
    field_weights : dict mapping field name to float, or None
        Per-field weights for log-odds conjunction.  Must be non-negative
        and sum to 1.  If None, equal weights are used.
    alpha : float, str, or None
        Confidence scaling exponent for log-odds conjunction.
        ``"auto"`` resolves to 0.5 (sqrt(n) scaling).
    base_rate : float, str, or None
        Passed through to each per-field ``BayesianBM25Scorer``.
    k1 : float
        BM25 k1 parameter.
    b : float
        BM25 b parameter.
    method : str
        BM25 variant: ``"robertson"``, ``"lucene"``, or ``"atire"``.
    """

    def __init__(
        self,
        fields: list[str],
        field_weights: dict[str, float] | None = None,
        alpha: float | str | None = "auto",
        base_rate: float | str | None = None,
        k1: float = 1.2,
        b: float = 0.75,
        method: str = "robertson",
        calibration: str = "corpus",
        expected_relevant: float | None = None,
        kappa: float | None = None,
        ceiling: float | None = None,
        field_ceilings: dict[str, float] | None = None,
        calibration_context: CalibrationContext | None = None,
    ) -> None:
        if not fields:
            raise ValueError("fields must be a non-empty list")
        if len(fields) != len(set(fields)):
            raise ValueError("fields must not contain duplicates")

        self._calibration_context = (
            CalibrationContext(
                reference_population="corpus",
                count_source="convention" if expected_relevant is None else "supplied",
                slope_source="convention" if kappa is None else "supplied",
                ceiling_source="convention" if ceiling is None else "supplied",
            ) if calibration_context is None else calibration_context
        )
        if not isinstance(self._calibration_context, CalibrationContext):
            raise ValueError("calibration_context must be a CalibrationContext")
        if self._calibration_context.reference_population != "corpus":
            raise ValueError("the scorer calibrates the corpus reference population")
        expected_relevant = 1.0 if expected_relevant is None else float(expected_relevant)
        kappa = 1.0 if kappa is None else float(kappa)
        ceiling = 1.0 if ceiling is None else float(ceiling)
        if not np.isfinite(expected_relevant) or expected_relevant <= 0.0:
            raise ValueError("expected_relevant must be positive and finite")
        if not np.isfinite(kappa) or kappa <= 0.0:
            raise ValueError("kappa must be positive and finite")
        if not np.isfinite(ceiling) or not 0.0 < ceiling <= 1.0:
            raise ValueError("ceiling must be finite and in (0, 1]")
        if isinstance(alpha, str) and alpha not in ("auto", "correlation"):
            raise ValueError("string alpha must be 'auto' or 'correlation'")
        self._fields = list(fields)
        self._alpha = alpha
        self._base_rate = base_rate
        self._k1 = k1
        self._b = b
        self._method = method
        if calibration not in ("corpus", "query"):
            raise ValueError("calibration must be 'corpus' or 'query'")
        if calibration == "corpus" and (ceiling != 1.0 or field_ceilings is not None):
            raise ValueError("ceiling and field_ceilings require calibration='query'")
        self._calibration = calibration
        self._expected_relevant = expected_relevant
        self._kappa = kappa
        self._ceiling = ceiling
        if field_ceilings is None:
            self._field_ceilings = {f: 1.0 for f in fields}
        else:
            unknown = set(field_ceilings) - set(fields)
            if unknown:
                raise ValueError(f"field_ceilings contains unknown fields {sorted(unknown)}")
            self._field_ceilings = {}
            for f in fields:
                fc = float(field_ceilings.get(f, 1.0))
                if not np.isfinite(fc) or not (0.0 < fc <= 1.0):
                    raise ValueError(f"field_ceilings[{f!r}] must be finite and in (0, 1]")
                self._field_ceilings[f] = fc

        # Resolve field weights
        if field_weights is None:
            n = len(fields)
            self._field_weights = {f: 1.0 / n for f in fields}
        else:
            for f in fields:
                if f not in field_weights:
                    raise ValueError(
                        f"field_weights missing key {f!r}"
                    )
            weight_sum = sum(field_weights[f] for f in fields)
            if abs(weight_sum - 1.0) > 1e-6:
                raise ValueError(
                    f"field_weights must sum to 1, got {weight_sum}"
                )
            self._field_weights = {f: field_weights[f] for f in fields}
            if any(not np.isfinite(w) or w < 0.0 for w in self._field_weights.values()):
                raise ValueError("field_weights must be finite and non-negative")

        # Per-field scorers (populated by index())
        self._scorers: dict[str, BayesianBM25Scorer] = {}
        self._num_docs: int = 0

    @property
    def num_docs(self) -> int:
        """Number of indexed documents."""
        return self._num_docs

    @property
    def fields(self) -> list[str]:
        """Ordered list of field names."""
        return list(self._fields)

    @property
    def field_weights(self) -> dict[str, float]:
        """Per-field weights for log-odds conjunction."""
        return dict(self._field_weights)

    def index(
        self,
        documents: list[dict[str, list[str]]],
        show_progress: bool = True,
    ) -> None:
        """Build per-field BM25 indexes.

        Parameters
        ----------
        documents : list of dict
            Each document is a dict mapping field name to a list of tokens.
            Every document must contain all fields.
        show_progress : bool
            Whether to show progress bars during indexing.
        """
        if (
            self._calibration == "query"
            and self._expected_relevant >= self._ceiling * len(documents)
        ):
            raise ValueError("expected_relevant must be less than ceiling * population size")
        for i, doc in enumerate(documents):
            for field in self._fields:
                if field not in doc:
                    raise ValueError(
                        f"Document {i} missing field {field!r}"
                    )

        self._scorers = {}
        for field in self._fields:
            scorer = BayesianBM25Scorer(
                k1=self._k1,
                b=self._b,
                method=self._method,
                base_rate=self._base_rate,
                calibration=self._calibration,
                expected_relevant=self._expected_relevant,
                kappa=self._kappa,
                calibration_context=self._calibration_context,
            )
            field_corpus = [doc[field] for doc in documents]
            scorer.index(field_corpus, show_progress=show_progress)
            self._scorers[field] = scorer

        self._num_docs = len(documents)

    def get_probabilities(
        self,
        query_tokens: list[str],
        *,
        expected_relevant: float | None = None,
        kappa: float | None = None,
        ceiling: float | None = None,
    ) -> np.ndarray:
        """Get fused probabilities for all documents (dense array).

        Parameters
        ----------
        query_tokens : list of str
            Tokens for a single query.
        expected_relevant, kappa, ceiling : float or None
            Optional query-time overrides (require ``calibration="query"``).

        Returns
        -------
        probabilities : ndarray of shape (num_docs,)
            Fused relevance probability for every document.
        """
        if not self._scorers:
            raise RuntimeError("Call index() before get_probabilities().")

        if self._calibration == "query":
            evidence, model = self._query_count_model(
                query_tokens,
                expected_relevant=expected_relevant,
                kappa=kappa,
                ceiling=ceiling,
            )
            return np.asarray(model.probability(evidence))
        if any(v is not None for v in (expected_relevant, kappa, ceiling)):
            raise ValueError("query parameter overrides require calibration='query'")
        return np.asarray(sigmoid(self.get_log_odds(query_tokens)))

    def _query_count_model(
        self,
        query_tokens: list[str],
        *,
        expected_relevant: float | None = None,
        kappa: float | None = None,
        ceiling: float | None = None,
    ) -> tuple[np.ndarray, CountCalibration]:
        """Pool each field's evidence and constrain the fused corpus count."""
        if not self._scorers:
            raise RuntimeError("Call index() before scoring.")
        count = self._expected_relevant if expected_relevant is None else float(expected_relevant)
        slope = self._kappa if kappa is None else float(kappa)
        cap = self._ceiling if ceiling is None else float(ceiling)
        columns = []
        for field in self._fields:
            scorer = self._scorers[field]
            scores = scorer._raw_scores(query_tokens)
            calibration = scorer._calibration_from_scores(
                scores,
                expected_relevant=count,
                kappa=slope,
                ceiling=self._field_ceilings[field],
            )
            columns.append(calibration.evidence(scores))
        evidence_matrix = np.column_stack(columns)
        weights = np.array([self._field_weights[field] for field in self._fields])
        if self._alpha == "correlation":
            if len(self._fields) < 2:
                eff_alpha = 0.0
            else:
                try:
                    corr = evidence_correlation(evidence_matrix)
                    eff_alpha = confidence_exponent(len(self._fields), corr)
                except ValueError:
                    eff_alpha = 0.5
        else:
            eff_alpha = _resolve_alpha(self._alpha, default=0.5)
        pooled = np.asarray(log_odds_fusion(
            evidence_matrix, alpha=eff_alpha, weights=weights,
        ))
        model = calibrate_count(
            pooled, count, ceiling=cap,
            context=self._calibration_context,
        )
        return pooled, model

    def get_ranking_scores(
        self,
        query_tokens: list[str],
        *,
        expected_relevant: float | None = None,
        kappa: float | None = None,
        ceiling: float | None = None,
    ) -> np.ndarray:
        """Keep the latent fused ordering when a posterior ceiling saturates."""
        if self._calibration == "query":
            evidence, model = self._query_count_model(
                query_tokens,
                expected_relevant=expected_relevant,
                kappa=kappa,
                ceiling=ceiling,
            )
            return np.asarray(model.ranking_score(evidence))
        if any(v is not None for v in (expected_relevant, kappa, ceiling)):
            raise ValueError("query parameter overrides require calibration='query'")
        return self.get_log_odds(query_tokens)

    def get_log_odds(
        self,
        query_tokens: list[str],
        *,
        expected_relevant: float | None = None,
        kappa: float | None = None,
        ceiling: float | None = None,
    ) -> np.ndarray:
        """Get fused log-odds for all documents (dense array).

        The per-field posteriors are pooled in log-odds space without
        passing through a probability, so documents with strong evidence
        keep their order where the fused probability would round to 1.
        A field in which a document matches no query term has
        probability 0; its log-odds are bounded below at the logit of
        the probability clamp, which is the value
        :meth:`get_probabilities` uses for it.

        Parameters
        ----------
        query_tokens : list of str
            Tokens for a single query.

        Returns
        -------
        log_odds : ndarray of shape (num_docs,)
            Fused log-odds of relevance for every document.
        """
        if not self._scorers:
            raise RuntimeError("Call index() before get_log_odds().")
        if self._calibration == "query":
            evidence, model = self._query_count_model(
                query_tokens,
                expected_relevant=expected_relevant,
                kappa=kappa,
                ceiling=ceiling,
            )
            return np.asarray(model.log_odds(evidence))
        if any(v is not None for v in (expected_relevant, kappa, ceiling)):
            raise ValueError("query parameter overrides require calibration='query'")

        field_log_odds = np.column_stack([
            self._scorers[field].get_log_odds(query_tokens)
            for field in self._fields
        ])
        field_log_odds = np.maximum(field_log_odds, float(logit(_EPSILON)))

        weights = np.array(
            [self._field_weights[f] for f in self._fields],
            dtype=np.float64,
        )
        effective_alpha = (
            0.5
            if self._alpha == "correlation"
            else _resolve_alpha(self._alpha, default=0.5)
        )

        return np.asarray(
            log_odds_fusion(field_log_odds, alpha=effective_alpha, weights=weights),
            dtype=np.float64,
        )

    def retrieve(
        self,
        query_tokens: list[str],
        k: int = 10,
        return_log_odds: bool = False,
        explain: bool = False,
        *,
        expected_relevant: float | None = None,
        kappa: float | None = None,
        ceiling: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | RetrievalResult:
        """Retrieve top-k documents by fused relevance.

        Documents are ranked on the unsaturated ranking score; returned
        values are probabilities unless ``return_log_odds`` is set. When
        ``explain=True``, returns a :class:`RetrievalResult` containing
        per-document fused traces alongside ``ranking_scores`` and
        ``posterior_log_odds``.
        """
        if self._calibration == "query":
            evidence, model = self._query_count_model(
                query_tokens,
                expected_relevant=expected_relevant,
                kappa=kappa,
                ceiling=ceiling,
            )
            ranking = np.asarray(model.ranking_score(evidence))
            log_odds = np.asarray(model.log_odds(evidence))
            calibrations: list[CountCalibration] | None = [model]
        else:
            if any(v is not None for v in (expected_relevant, kappa, ceiling)):
                raise ValueError("query parameter overrides require calibration='query'")
            log_odds = self.get_log_odds(query_tokens)
            ranking = log_odds
            calibrations = None
        k = min(k, len(log_odds))
        top_k_ids = np.argsort(-ranking, kind="stable")[:k]
        selected_ranking = ranking[top_k_ids]
        selected_lo = log_odds[top_k_ids]
        values = (
            selected_lo
            if return_log_odds
            else np.asarray(sigmoid(selected_lo), dtype=np.float64)
        )
        if not explain:
            return top_k_ids, values

        from bayesian_bm25.debug import FusionDebugger

        first_scorer = self._scorers[self._fields[0]]
        debugger = FusionDebugger(first_scorer._transform)
        field_ev_cols = (
            [
                self._scorers[f].calibrate_query(
                    query_tokens,
                    expected_relevant=expected_relevant,
                    kappa=kappa,
                ).evidence(self._scorers[f]._raw_scores(query_tokens))
                for f in self._fields
            ]
            if self._calibration == "query"
            else [self._scorers[f].get_probabilities(query_tokens) for f in self._fields]
        )
        weights_arr = np.array([self._field_weights[f] for f in self._fields], dtype=np.float64)
        eff_alpha = (
            0.5
            if self._alpha == "correlation"
            else _resolve_alpha(self._alpha, default=0.5)
        )
        explanations = []
        for pos, did_np in enumerate(top_k_ids):
            did = int(did_np)
            if self._calibration == "query" and calibrations is not None:
                field_vals = [float(col[did]) for col in field_ev_cols]
                trace = debugger.trace_fusion(
                    field_vals,
                    names=list(self._fields),
                    method="log_odds",
                    alpha=eff_alpha,
                    weights=weights_arr,
                    from_log_odds=True,
                )
                trace.posterior_log_odds = float(selected_lo[pos])
                trace.fused_probability = float(sigmoid(selected_lo[pos]))
            else:
                field_vals = [float(col[did]) for col in field_ev_cols]
                trace = debugger.trace_fusion(
                    field_vals,
                    names=list(self._fields),
                    method="log_odds",
                    alpha=eff_alpha,
                    weights=weights_arr,
                )
            explanations.append(trace)

        return RetrievalResult(
            doc_ids=top_k_ids[np.newaxis, :],
            probabilities=values[np.newaxis, :],
            explanations=[explanations],
            calibrations=calibrations,
            ranking_scores=selected_ranking[np.newaxis, :],
            posterior_log_odds=selected_lo[np.newaxis, :],
        )

    def add_documents(
        self,
        new_documents: list[dict[str, list[str]]],
        show_progress: bool = True,
    ) -> None:
        """Add documents to the multi-field index.

        Since the underlying BM25 engine requires IDF recomputation,
        this method appends the new documents and rebuilds per-field
        indexes.

        Parameters
        ----------
        new_documents : list of dict
            Documents to add, same format as ``index()``.
        show_progress : bool
            Whether to show progress bars during reindexing.
        """
        if not self._scorers:
            raise RuntimeError("Call index() before add_documents().")

        for i, doc in enumerate(new_documents):
            for field in self._fields:
                if field not in doc:
                    raise ValueError(
                        f"New document {i} missing field {field!r}"
                    )

        for field in self._fields:
            new_field_corpus = [doc[field] for doc in new_documents]
            self._scorers[field].add_documents(
                new_field_corpus, show_progress=show_progress
            )

        self._num_docs += len(new_documents)
