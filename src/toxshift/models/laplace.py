"""Post-hoc last-layer Laplace approximation for multi-label (masked BCE) classifiers.

For a network ``f_k(x) = w_k · φ(x) + b_k`` with K independent sigmoid outputs, the
log-likelihood for task k depends only on ``w_k``, so the generalised Gauss-Newton Hessian
is block-diagonal across tasks and the Laplace posterior factorises into K independent
Gaussians::

    q(w_k) = N(w_k | w_k*, Σ_k),   Σ_k^{-1} = Φ_kᵀ diag(p_k (1 - p_k)) Φ_k + λ_k I

where ``Φ_k`` holds the penultimate features (with a bias column) of the compounds that have an
observed label for task k and ``p_k = σ(Φ_k w_k*)``. For a logistic likelihood the GGN equals
the exact Hessian, so this is K Bayesian logistic regressions on learned features.

The prior precision ``λ_k`` is chosen per task by maximising the Laplace evidence with the MAP
held fixed (post-hoc marginal-likelihood tuning, as in Daxberger et al., 2021). Because the
log-likelihood term does not depend on λ, the objective reduces to::

    L(λ) = -(λ/2) ||w*||² + (D/2) log λ - (1/2) log det(H + λ I)

Predictions sample the marginal logit distribution ``f ~ N(Φ w*, diag(Φ Σ Φᵀ))`` and push the
samples through the sigmoid, which yields a Monte-Carlo predictive compatible with the
entropy decomposition used for ensembles and MC dropout.

The same class applied to raw fingerprints with a logistic-regression MAP gives a Bayesian
logistic-regression baseline.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit


def _add_bias(phi: np.ndarray) -> np.ndarray:
    phi = np.asarray(phi, dtype=np.float64)
    return np.hstack([phi, np.ones((len(phi), 1))])


class LastLayerLaplace:
    def __init__(
        self,
        prior_precision: float | None = None,
        *,
        prior_grid: np.ndarray | None = None,
    ):
        """With ``prior_precision=None``, λ is chosen per task by marginal likelihood over
        ``prior_grid``."""
        self.prior_precision = prior_precision
        self.prior_grid = np.logspace(-3, 4, 36) if prior_grid is None else np.asarray(prior_grid)
        self.W_: np.ndarray | None = None  # (K, D)
        self.L_: np.ndarray | None = None  # (K, D, D) Cholesky factors of Σ_k
        self.lambda_: np.ndarray | None = None  # (K,)
        self.log_evidence_: np.ndarray | None = None  # (K,)

    @staticmethod
    def _log_evidence(lam: float, w: np.ndarray, eigvals: np.ndarray) -> float:
        d = len(w)
        log_det = np.sum(np.log(eigvals + lam))
        return -0.5 * lam * float(w @ w) + 0.5 * d * np.log(lam) - 0.5 * log_det

    def fit(
        self, phi: np.ndarray, y: np.ndarray, weight: np.ndarray, bias: np.ndarray
    ) -> LastLayerLaplace:
        """Fit the posterior.

        phi    : (N, H) penultimate features of the training compounds
        y      : (N, K) labels with NaN for unobserved entries
        weight : (K, H) trained last-layer weights (the MAP)
        bias   : (K,)   trained last-layer biases
        """
        Phi = _add_bias(phi)
        W = np.hstack([np.asarray(weight, dtype=np.float64), np.asarray(bias)[:, None]])
        K, D = W.shape
        L = np.empty((K, D, D))
        lam_out = np.empty(K)
        log_ev = np.empty(K)

        for k in range(K):
            mask = ~np.isnan(y[:, k])
            Phi_k = Phi[mask]
            p = expit(Phi_k @ W[k])
            H = (Phi_k * (p * (1 - p))[:, None]).T @ Phi_k  # GGN == exact Hessian for logistic
            H = 0.5 * (H + H.T)

            if self.prior_precision is None:
                eigvals = np.linalg.eigvalsh(H)
                evidence = [self._log_evidence(lam, W[k], eigvals) for lam in self.prior_grid]
                best = int(np.argmax(evidence))
                lam_out[k], log_ev[k] = self.prior_grid[best], evidence[best]
            else:
                lam_out[k] = self.prior_precision
                log_ev[k] = np.nan

            precision = H + lam_out[k] * np.eye(D)
            cov = np.linalg.inv(precision)
            cov = 0.5 * (cov + cov.T)
            L[k] = np.linalg.cholesky(cov)

        self.W_, self.L_, self.lambda_, self.log_evidence_ = W, L, lam_out, log_ev
        return self

    def logit_moments(self, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and variance of the Gaussian logit posterior for each (compound, task)."""
        if self.W_ is None or self.L_ is None:
            raise RuntimeError("call fit() first")
        Phi = _add_bias(phi)
        mean = Phi @ self.W_.T  # (N, K)
        var = np.stack([np.sum((Phi @ self.L_[k]) ** 2, axis=1) for k in range(len(self.W_))], 1)
        return mean, var

    def predict_samples(
        self, phi: np.ndarray, *, n_samples: int = 100, seed: int | None = None
    ) -> np.ndarray:
        """Monte-Carlo predictive probabilities, shape ``(n_samples, N, K)``."""
        mean, var = self.logit_moments(phi)
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n_samples, *mean.shape))
        return expit(mean[None] + np.sqrt(var)[None] * z).astype(np.float32)

    def predict_probit(self, phi: np.ndarray) -> np.ndarray:
        """MacKay's probit approximation to the predictive mean, shape ``(N, K)``."""
        mean, var = self.logit_moments(phi)
        return expit(mean / np.sqrt(1.0 + np.pi * var / 8.0)).astype(np.float32)
