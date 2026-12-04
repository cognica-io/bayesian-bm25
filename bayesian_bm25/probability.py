#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Bayesian probability transforms for BM25 scores.

Implements the sigmoid likelihood + composite prior + Bayesian posterior
framework from "Bayesian BM25" for converting raw BM25 retrieval scores
into calibrated probabilities.

All functions operate on numpy arrays (vectorized) and scalars.
"""

from __future__ import annotations

import numpy as np

_EPSILON = 1e-10
_ALPHA_MIN = 0.01


def _clamp_probability(p: np.ndarray | float) -> np.ndarray | float:
    """Clamp probability to [epsilon, 1 - epsilon] for numerical stability (Eq. 40)."""
    return np.clip(p, _EPSILON, 1.0 - _EPSILON)


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable sigmoid function.

    Uses the split formulation to avoid overflow:
      x >= 0: 1 / (1 + exp(-x))
      x <  0: exp(x) / (1 + exp(x))
    """
    x = np.asarray(x, dtype=np.float64)
    pos = 1.0 / (1.0 + np.exp(-np.clip(x, 0, None)))
    exp_x = np.exp(np.clip(x, None, 0))
    neg = exp_x / (1.0 + exp_x)
    result = np.where(x >= 0, pos, neg)
    return float(result) if result.ndim == 0 else result


def logit(p: np.ndarray | float) -> np.ndarray | float:
    """Logit (inverse sigmoid): log(p / (1 - p))."""
    p = _clamp_probability(np.asarray(p, dtype=np.float64))
    result = np.log(p / (1.0 - p))
    return float(result) if result.ndim == 0 else result


class BayesianProbabilityTransform:
    """Transforms raw BM25 scores into calibrated probabilities.

    Parameters
    ----------
    alpha : float
        Steepness of the sigmoid likelihood function.
    beta : float
        Midpoint (shift) of the sigmoid likelihood function.
    base_rate : float or None
        Corpus-level base rate of relevance, in (0, 1).  When set,
        the posterior includes base_rate via a two-step Bayes update
        (Remark 4.4.5), equivalent to
        sigmoid(logit(L) + logit(base_rate) + logit(prior)).
        None (default) disables base rate correction for backward
        compatibility.  base_rate=0.5 is neutral (logit(0.5) = 0).
    """

    _VALID_MODES = ("balanced", "prior_aware", "prior_free")
    _VALID_FIT_METHODS = ("gradient", "newton")

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.0,
        base_rate: float | None = None,
        prior_fn: callable | None = None,
    ) -> None:
        if base_rate is not None and not (0.0 < base_rate < 1.0):
            raise ValueError(
                f"base_rate must be in (0, 1), got {base_rate}"
            )
        self.alpha = alpha
        self.beta = beta
        self.base_rate = base_rate
        self._prior_fn = prior_fn
        self._logit_base_rate: float | None = (
            float(logit(base_rate)) if base_rate is not None else None
        )
        self._training_mode: str = "balanced"
        self._n_updates: int = 0
        self._grad_alpha_ema: float = 0.0
        self._grad_beta_ema: float = 0.0
        self._alpha_avg: float = alpha
        self._beta_avg: float = beta

    @property
    def averaged_alpha(self) -> float:
        """EMA-averaged alpha for stable inference after online updates."""
        return self._alpha_avg

    @property
    def averaged_beta(self) -> float:
        """EMA-averaged beta for stable inference after online updates."""
        return self._beta_avg

    def likelihood(self, score: np.ndarray | float) -> np.ndarray | float:
        """Sigmoid likelihood: sigma(alpha * (score - beta))  (Eq. 20)."""
        return sigmoid(self.alpha * (np.asarray(score, dtype=np.float64) - self.beta))

    @staticmethod
    def tf_prior(tf: np.ndarray | float) -> np.ndarray | float:
        """Term-frequency prior: 0.2 + 0.7 * min(1, tf / 10)  (Eq. 25)."""
        tf = np.asarray(tf, dtype=np.float64)
        result = 0.2 + 0.7 * np.minimum(1.0, tf / 10.0)
        return float(result) if result.ndim == 0 else result

    @staticmethod
    def norm_prior(doc_len_ratio: np.ndarray | float) -> np.ndarray | float:
        """Document-length normalisation prior (Eq. 26).

        P_norm = 0.3 + 0.6 * (1 - min(1, |doc_len_ratio - 0.5| * 2))

        where doc_len_ratio = doc_len / avgdl.  The prior peaks at 0.9
        when doc_len_ratio = 0.5 and falls to a floor of 0.3 at
        doc_len_ratio = 0.0 and doc_len_ratio >= 1.0.
        """
        r = np.asarray(doc_len_ratio, dtype=np.float64)
        result = 0.3 + 0.6 * (1.0 - np.minimum(1.0, np.abs(r - 0.5) * 2.0))
        return float(result) if result.ndim == 0 else result

    @staticmethod
    def composite_prior(
        tf: np.ndarray | float,
        doc_len_ratio: np.ndarray | float,
    ) -> np.ndarray | float:
        """Composite prior: clamp(0.7 * P_tf + 0.3 * P_norm, 0.1, 0.9)  (Eq. 27)."""
        p_tf = BayesianProbabilityTransform.tf_prior(tf)
        p_norm = BayesianProbabilityTransform.norm_prior(doc_len_ratio)
        result = np.clip(0.7 * p_tf + 0.3 * p_norm, 0.1, 0.9)
        return float(result) if np.ndim(result) == 0 else result

    @staticmethod
    def posterior(
        likelihood_val: np.ndarray | float,
        prior: np.ndarray | float,
        base_rate: float | None = None,
    ) -> np.ndarray | float:
        """Bayesian posterior via two-step Bayes update (Eq. 22, Remark 4.4.5).

        Without base_rate:
            P = L*p / (L*p + (1-L)*(1-p))

        With base_rate (two-step, avoids expensive logit/sigmoid):
            Step 1: p1 = L*p / (L*p + (1-L)*(1-p))
            Step 2: P  = p1*br / (p1*br + (1-p1)*(1-br))

        Equivalent to sigmoid(logit(L) + logit(prior) + logit(base_rate)).
        """
        l_val = np.asarray(likelihood_val, dtype=np.float64)
        p = np.asarray(prior, dtype=np.float64)
        numerator = l_val * p
        denominator = numerator + (1.0 - l_val) * (1.0 - p)
        result = _clamp_probability(numerator / denominator)
        if base_rate is not None:
            br = np.float64(base_rate)
            numerator_br = result * br
            denominator_br = numerator_br + (1.0 - result) * (1.0 - br)
            result = _clamp_probability(numerator_br / denominator_br)
        return float(result) if np.ndim(result) == 0 else result

    def score_to_probability(
        self,
        score: np.ndarray | float,
        tf: np.ndarray | float,
        doc_len_ratio: np.ndarray | float,
    ) -> np.ndarray | float:
        """Full pipeline: BM25 score -> calibrated probability.

        Computes likelihood from the score, composite prior from tf and
        doc_len_ratio, then applies the Bayesian posterior formula.
        When base_rate is set, the posterior includes base_rate via a
        two-step Bayes update (Remark 4.4.5).

        In prior_free mode (C3), uses prior=0.5 so the posterior equals the
        likelihood, ignoring the composite prior at inference time.

        When ``prior_fn`` is set and mode is not ``"prior_free"``, the
        custom prior function replaces the composite prior (Section 12.2 #6).
        """
        l_val = self.likelihood(score)

        if self._training_mode == "prior_free":
            prior = np.float64(0.5)
        elif self._prior_fn is not None:
            prior = _clamp_probability(
                np.asarray(
                    self._prior_fn(score, tf, doc_len_ratio), dtype=np.float64
                )
            )
        else:
            prior = self.composite_prior(tf, doc_len_ratio)

        return self.posterior(l_val, prior, base_rate=self.base_rate)

    def log_likelihood_ratio(self, score: np.ndarray | float) -> np.ndarray | float:
        """Evidence of a score: alpha * (score - beta), the logit of Eq. 20.

        This is the log-likelihood ratio of the sigmoid likelihood model,
        returned without passing through a probability, so it is not
        subject to the rounding of ``sigmoid`` or to epsilon clamping.
        """
        result = self.alpha * (np.asarray(score, dtype=np.float64) - self.beta)
        return float(result) if result.ndim == 0 else result

    def score_to_log_odds(
        self,
        score: np.ndarray | float,
        tf: np.ndarray | float,
        doc_len_ratio: np.ndarray | float,
    ) -> np.ndarray | float:
        """Full pipeline in log-odds: BM25 score -> posterior log-odds.

        Computes

            alpha * (score - beta) + logit(prior) [+ logit(base_rate)]

        which is the logit of :meth:`score_to_probability` evaluated
        without rounding or clamping.  A probability-valued score is
        injective in the evidence only while the log-odds stay below
        about 36.7 in double precision (and below 23.0 after epsilon
        clamping); above that documents tie.  Rank, prune and fuse on
        this value and convert to a probability only to report or
        threshold it.

        The prior follows the same rules as :meth:`score_to_probability`:
        0.5 in prior_free mode, ``prior_fn`` when one is set, and the
        composite prior otherwise.
        """
        log_odds = np.asarray(self.log_likelihood_ratio(score), dtype=np.float64)

        if self._training_mode != "prior_free":
            if self._prior_fn is not None:
                prior = _clamp_probability(
                    np.asarray(
                        self._prior_fn(score, tf, doc_len_ratio), dtype=np.float64
                    )
                )
            else:
                prior = self.composite_prior(tf, doc_len_ratio)
            log_odds = log_odds + np.asarray(logit(prior), dtype=np.float64)

        if self._logit_base_rate is not None:
            log_odds = log_odds + self._logit_base_rate

        return float(log_odds) if np.ndim(log_odds) == 0 else log_odds

    def wand_upper_bound_log_odds(
        self,
        bm25_upper_bound: np.ndarray | float,
        p_max: float = 0.9,
    ) -> np.ndarray | float:
        """WAND upper bound in log-odds space.

        The posterior log-odds are increasing in the score and in the
        prior, so a BM25 score upper bound ``U`` and the prior maximum
        ``p_max`` give the exact bound

            alpha * (U - beta) + logit(p_max) [+ logit(base_rate)].

        Unlike :meth:`wand_upper_bound`, the bound stays strictly
        increasing in ``U`` for arbitrarily large scores, so it keeps
        discriminating between candidates whose probability bounds have
        saturated.

        Parameters
        ----------
        bm25_upper_bound : float or array
            Standard BM25 upper bound score(s).
        p_max : float
            Upper bound on the prior (default 0.9, the maximum of the
            composite prior).

        Returns
        -------
        Upper bound(s) on the posterior log-odds.
        """
        if not (0.0 < p_max < 1.0):
            raise ValueError(f"p_max must be in (0, 1), got {p_max}")
        log_odds = np.asarray(
            self.log_likelihood_ratio(bm25_upper_bound), dtype=np.float64
        ) + float(logit(p_max))
        if self._logit_base_rate is not None:
            log_odds = log_odds + self._logit_base_rate
        return float(log_odds) if np.ndim(log_odds) == 0 else log_odds

    def wand_upper_bound(
        self,
        bm25_upper_bound: np.ndarray | float,
        p_max: float = 0.9,
    ) -> np.ndarray | float:
        """Compute the Bayesian WAND upper bound for safe document pruning (Theorem 6.1.2).

        Given a standard BM25 upper bound per term, computes the tightest
        safe Bayesian probability upper bound by assuming the maximum
        possible prior (p_max from Theorem 4.2.4).

        The upper bound is:
            L_max = sigmoid(alpha * (bm25_upper_bound - beta))
            P_max = posterior(L_max, p_max [, base_rate])

        Any document's actual Bayesian probability is guaranteed to be
        at most this value, making it safe for WAND-style pruning.

        Parameters
        ----------
        bm25_upper_bound : float or array
            Standard BM25 upper bound score(s) per term.
        p_max : float
            Global prior upper bound from composite_prior clamp (default 0.9,
            which is the maximum of Eq. 27).

        Returns
        -------
        Bayesian probability upper bound(s) for safe pruning.
        """
        l_max = self.likelihood(bm25_upper_bound)
        return self.posterior(l_max, p_max, base_rate=self.base_rate)

    def _prior_log_odds_for_training(
        self,
        scores: np.ndarray,
        tfs: np.ndarray,
        doc_len_ratios: np.ndarray,
    ) -> np.ndarray:
        """Additive prior log-odds term used by prior_aware training."""
        if self._prior_fn is not None:
            priors = _clamp_probability(
                np.asarray(self._prior_fn(scores, tfs, doc_len_ratios), dtype=np.float64)
            )
        else:
            priors = np.asarray(self.composite_prior(tfs, doc_len_ratios), dtype=np.float64)
        offset = np.asarray(logit(priors), dtype=np.float64)
        if self._logit_base_rate is not None:
            offset = offset + self._logit_base_rate
        return offset

    @staticmethod
    def _fit_newton(
        scores: np.ndarray,
        labels: np.ndarray,
        weights: np.ndarray,
        offset_logits: np.ndarray,
        max_iterations: int,
        tolerance: float,
    ) -> tuple[float, float]:
        """Newton's method with backtracking on standardized scores.

        Fits ``logit P = u * z + v + offset_logits`` where
        ``z = (scores - mean) / std``, then maps back to ``(alpha, beta)``
        with ``alpha >= _ALPHA_MIN``.
        """
        w = weights / float(np.sum(weights))
        mean = float(np.sum(w * scores))
        std = float(np.sqrt(np.sum(w * (scores - mean) ** 2)))

        if not (std > 0.0):
            # Constant score: fix alpha at _ALPHA_MIN and solve 1D intercept.
            alpha = _ALPHA_MIN
            v = 0.0
            for _ in range(max_iterations):
                p = np.asarray(sigmoid(v + offset_logits), dtype=np.float64)
                grad = float(np.sum(w * (p - labels)))
                hess = float(np.sum(w * p * (1.0 - p)))
                step = grad / hess if hess > 1e-300 else grad
                v_new = v - step
                if abs(v_new - v) < tolerance:
                    v = v_new
                    break
                v = v_new
            return alpha, mean - v / alpha

        z = (scores - mean) / std

        def loss(u_val: float, v_val: float) -> float:
            logits = u_val * z + v_val + offset_logits
            return float(np.sum(w * (np.logaddexp(0.0, logits) - labels * logits)))

        pos_rate = float(_clamp_probability(float(np.sum(w * labels))))
        u = 0.0
        v = float(np.log(pos_rate / (1.0 - pos_rate)) - np.sum(w * offset_logits))
        current_loss = loss(u, v)

        for _ in range(max_iterations):
            logits = u * z + v + offset_logits
            pred = np.asarray(sigmoid(logits), dtype=np.float64)
            err = w * (pred - labels)
            curv = w * pred * (1.0 - pred)

            grad_u = float(np.sum(err * z))
            grad_v = float(np.sum(err))
            h_uu = float(np.sum(curv * z * z))
            h_uv = float(np.sum(curv * z))
            h_vv = float(np.sum(curv))

            det = h_uu * h_vv - h_uv * h_uv
            if det > 1e-300:
                step_u = (h_vv * grad_u - h_uv * grad_v) / det
                step_v = (h_uu * grad_v - h_uv * grad_u) / det
            else:
                step_u, step_v = grad_u, grad_v

            slope = grad_u * step_u + grad_v * step_v
            step_size = 1.0
            new_u, new_v = u - step_u, v - step_v
            new_loss = loss(new_u, new_v)
            while new_loss > current_loss - 1e-4 * step_size * slope and step_size > 1e-12:
                step_size *= 0.5
                new_u = u - step_size * step_u
                new_v = v - step_size * step_v
                new_loss = loss(new_u, new_v)

            change = max(abs(new_u - u), abs(new_v - v))
            if new_loss <= current_loss:
                u, v, current_loss = new_u, new_v, new_loss
            if change < tolerance or current_loss < 1e-12:
                break

        alpha = max(u / std, _ALPHA_MIN)
        beta = mean - v / alpha
        return float(alpha), float(beta)

    def fit(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        *,
        learning_rate: float = 0.01,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        mode: str = "balanced",
        tfs: np.ndarray | None = None,
        doc_len_ratios: np.ndarray | None = None,
        method: str = "gradient",
    ) -> None:
        """Learn alpha and beta by minimising binary cross-entropy.

        Three training modes are supported (C1/C2/C3 conditions):

        - ``"balanced"`` (C1, default): trains on the sigmoid likelihood
          pred = sigmoid(alpha*(s-beta)).
        - ``"prior_aware"`` (C2): trains on the full Bayesian posterior
          pred = sigmoid(alpha*(s-beta) + logit(prior) [+ logit(base_rate)])
          using ``prior_fn`` when set or the composite prior otherwise.
          Requires ``tfs`` and ``doc_len_ratios``.
        - ``"prior_free"`` (C3): same training as balanced, but at
          inference time ``score_to_probability`` uses prior=0.5
          (posterior = likelihood).

        Parameters
        ----------
        scores : array of BM25 scores
        labels : array of binary relevance labels (0 or 1)
        learning_rate : step size for gradient updates
        max_iterations : maximum number of optimization steps
        tolerance : convergence threshold on parameter change
        mode : str
            Training mode: "balanced", "prior_aware", or "prior_free".
        tfs : array or None
            Term frequencies per sample.  Required when mode="prior_aware".
        doc_len_ratios : array or None
            Document length ratios (doc_len / avgdl) per sample.
            Required when mode="prior_aware".
        method : str
            Optimization method: ``"gradient"`` (default) or ``"newton"``
            (well-conditioned Newton's method on standardized scores).
        """
        if mode not in self._VALID_MODES:
            raise ValueError(
                f"mode must be one of {self._VALID_MODES}, got {mode!r}"
            )
        if method not in self._VALID_FIT_METHODS:
            raise ValueError(
                f"method must be one of {self._VALID_FIT_METHODS}, got {method!r}"
            )
        if mode == "prior_aware" and (tfs is None or doc_len_ratios is None):
            raise ValueError(
                "tfs and doc_len_ratios are required when mode='prior_aware'"
            )

        scores = np.asarray(scores, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.float64)

        offset_logits = np.zeros_like(scores, dtype=np.float64)
        if mode == "prior_aware":
            tfs_arr = np.asarray(tfs, dtype=np.float64)
            dlr_arr = np.asarray(doc_len_ratios, dtype=np.float64)
            offset_logits = self._prior_log_odds_for_training(scores, tfs_arr, dlr_arr)

        if method == "newton":
            alpha, beta = self._fit_newton(
                scores, labels, np.ones_like(scores), offset_logits,
                max_iterations, tolerance,
            )
        else:
            alpha = self.alpha
            beta = self.beta

            for _ in range(max_iterations):
                # Under the canonical Bernoulli link, P = sigmoid(alpha*(s-beta) + offset),
                # the exact BCE gradients are:
                #   dBCE/dalpha = mean((P - y) * (s - beta))
                #   dBCE/dbeta  = mean((P - y) * (-alpha))
                logits = alpha * (scores - beta) + offset_logits
                predicted = _clamp_probability(sigmoid(logits))
                error = predicted - labels
                grad_alpha = np.mean(error * (scores - beta))
                grad_beta = np.mean(error * (-alpha))

                new_alpha = alpha - learning_rate * grad_alpha
                new_beta = beta - learning_rate * grad_beta

                if abs(new_alpha - alpha) < tolerance and abs(new_beta - beta) < tolerance:
                    alpha = new_alpha
                    beta = new_beta
                    break

                alpha = new_alpha
                beta = new_beta

        self.alpha = float(alpha)
        self.beta = float(beta)
        self._training_mode = mode
        self._n_updates = 0
        self._grad_alpha_ema = 0.0
        self._grad_beta_ema = 0.0
        self._alpha_avg = self.alpha
        self._beta_avg = self.beta

    def update(
        self,
        score: float | np.ndarray,
        label: float | np.ndarray,
        *,
        learning_rate: float = 0.01,
        momentum: float = 0.9,
        decay_tau: float = 1000.0,
        max_grad_norm: float = 1.0,
        avg_decay: float = 0.995,
        mode: str | None = None,
        tf: float | np.ndarray | None = None,
        doc_len_ratio: float | np.ndarray | None = None,
    ) -> None:
        """Online update of alpha and beta from a single observation or mini-batch.

        Uses SGD with exponential moving average (EMA) of gradients to
        smooth out noise from individual feedback signals.  Alpha is
        constrained to remain positive (a negative steepness would
        invert the score-probability relationship).

        After each parameter step, Polyak-style EMA averaging is applied
        to produce stable ``averaged_alpha`` and ``averaged_beta`` values
        that smooth out per-batch oscillation.

        Parameters
        ----------
        score : float or array
            BM25 score(s) for the observed document(s).
        label : float or array
            Relevance label(s): 1.0 for relevant, 0.0 for not relevant.
        learning_rate : float
            Base step size.  Decayed as lr / (1 + t / decay_tau).
        momentum : float
            EMA decay factor for gradient smoothing.  Higher values
            (closer to 1) smooth more aggressively.
        decay_tau : float
            Time constant for learning rate decay.  Larger values mean
            slower decay.  The effective rate at step t is
            learning_rate / (1 + t / decay_tau).
        max_grad_norm : float
            Maximum L2 norm for the gradient vector (alpha, beta).
            Gradients exceeding this norm are clipped to prevent
            catastrophic parameter changes from imbalanced batches.
        avg_decay : float
            Decay factor for Polyak parameter averaging.  The averaged
            parameters are updated as avg = decay * avg + (1-decay) * raw.
            Higher values (closer to 1) produce smoother averages.
        mode : str or None
            Training mode override.  If None, uses the mode set by the
            last call to ``fit()``, defaulting to ``"balanced"``.
        tf : float, array, or None
            Term frequency(ies).  Required when mode="prior_aware".
        doc_len_ratio : float, array, or None
            Document length ratio(s).  Required when mode="prior_aware".
        """
        effective_mode = mode if mode is not None else self._training_mode
        if effective_mode not in self._VALID_MODES:
            raise ValueError(
                f"mode must be one of {self._VALID_MODES}, got {effective_mode!r}"
            )
        if effective_mode == "prior_aware" and (tf is None or doc_len_ratio is None):
            raise ValueError(
                "tf and doc_len_ratio are required when mode='prior_aware'"
            )

        score = np.atleast_1d(np.asarray(score, dtype=np.float64))
        label = np.atleast_1d(np.asarray(label, dtype=np.float64))

        offset_logits = np.zeros_like(score, dtype=np.float64)
        if effective_mode == "prior_aware":
            tf_arr = np.atleast_1d(np.asarray(tf, dtype=np.float64))
            dlr_arr = np.atleast_1d(np.asarray(doc_len_ratio, dtype=np.float64))
            offset_logits = self._prior_log_odds_for_training(score, tf_arr, dlr_arr)

        logits = self.alpha * (score - self.beta) + offset_logits
        predicted = _clamp_probability(sigmoid(logits))
        error = predicted - label
        grad_alpha = float(np.mean(error * (score - self.beta)))
        grad_beta = float(np.mean(error * (-self.alpha)))

        if mode is not None:
            self._training_mode = effective_mode

        # EMA smoothing of gradients
        self._grad_alpha_ema = momentum * self._grad_alpha_ema + (1 - momentum) * grad_alpha
        self._grad_beta_ema = momentum * self._grad_beta_ema + (1 - momentum) * grad_beta

        # Bias correction for early updates
        self._n_updates += 1
        correction = 1.0 - momentum ** self._n_updates
        corrected_grad_alpha = self._grad_alpha_ema / correction
        corrected_grad_beta = self._grad_beta_ema / correction

        # Gradient clipping to prevent parameter collapse from imbalanced batches
        grad_norm = np.sqrt(corrected_grad_alpha ** 2 + corrected_grad_beta ** 2)
        if grad_norm > max_grad_norm:
            scale = max_grad_norm / grad_norm
            corrected_grad_alpha *= scale
            corrected_grad_beta *= scale

        # Learning rate decay: lr / (1 + t / tau)
        effective_lr = learning_rate / (1.0 + self._n_updates / decay_tau)

        self.alpha -= effective_lr * corrected_grad_alpha
        self.beta -= effective_lr * corrected_grad_beta

        # Alpha must stay positive (steepness cannot be inverted)
        if self.alpha < _ALPHA_MIN:
            self.alpha = _ALPHA_MIN

        # Polyak parameter averaging for stable inference
        self._alpha_avg = avg_decay * self._alpha_avg + (1.0 - avg_decay) * self.alpha
        self._beta_avg = avg_decay * self._beta_avg + (1.0 - avg_decay) * self.beta


def __getattr__(name: str):
    """Preserve the public import after splitting the main classes."""
    if name == "TemporalBayesianTransform":
        from bayesian_bm25.temporal_bayesian_transform import TemporalBayesianTransform

        globals()[name] = TemporalBayesianTransform
        return TemporalBayesianTransform
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
