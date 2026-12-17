"""Classical per-task baselines: L2 logistic regression and random forest.

Both return probability *samples* of shape ``(S, N, K)`` so they plug into the same
uncertainty and evaluation code as the neural models. Logistic regression has a single
sample; the random forest returns one sample per tree so that tree disagreement can be used
as an uncertainty estimate.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def _fit_per_task(X, Y, make_model):
    models = []
    for k in range(Y.shape[1]):
        mask = ~np.isnan(Y[:, k])
        yk = Y[mask, k].astype(int)
        if len(np.unique(yk)) < 2:
            models.append(None)
            continue
        models.append(make_model().fit(X[mask], yk))
    return models


def fit_logreg(X: np.ndarray, Y: np.ndarray, *, C: float = 0.1, seed: int = 0) -> list:
    return _fit_per_task(
        X,
        Y,
        lambda: LogisticRegression(C=C, max_iter=5000, solver="lbfgs", random_state=seed),
    )


def predict_logreg(models: list, X: np.ndarray) -> np.ndarray:
    out = np.full((1, len(X), len(models)), 0.5, dtype=np.float32)
    for k, m in enumerate(models):
        if m is not None:
            out[0, :, k] = m.predict_proba(X)[:, 1]
    return out


def logreg_params(models: list, n_features: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(weight (K, D), bias (K,))`` for use as a MAP in ``LastLayerLaplace``."""
    K = len(models)
    W = np.zeros((K, n_features))
    b = np.zeros(K)
    for k, m in enumerate(models):
        if m is not None:
            W[k] = m.coef_[0]
            b[k] = m.intercept_[0]
    return W, b


def fit_rf(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    n_estimators: int = 500,
    min_samples_leaf: int = 1,
    seed: int = 0,
    n_jobs: int = -1,
) -> list:
    return _fit_per_task(
        X,
        Y,
        lambda: RandomForestClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            n_jobs=n_jobs,
            random_state=seed,
        ),
    )


def predict_rf(models: list, X: np.ndarray) -> np.ndarray:
    """Per-tree positive-class probabilities, shape ``(n_estimators, N, K)``."""
    n_trees = next(len(m.estimators_) for m in models if m is not None)
    out = np.full((n_trees, len(X), len(models)), 0.5, dtype=np.float32)
    Xf = X.astype(np.float32, copy=False)
    for k, m in enumerate(models):
        if m is None:
            continue
        pos = list(m.classes_).index(1)
        for t, tree in enumerate(m.estimators_):
            out[t, :, k] = tree.predict_proba(Xf)[:, pos]
    return out
