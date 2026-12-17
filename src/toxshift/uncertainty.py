"""Uncertainty summaries from probability samples, and split-conformal prediction.

All functions take ``P`` of shape ``(S, N, K)``: ``S`` Monte-Carlo samples (ensemble members,
dropout passes, Laplace draws or RF trees) of positive-class probability for ``N`` compounds
and ``K`` tasks. A deterministic model is the special case ``S = 1``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import xlogy

EPS = 1e-7


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(xlogy(p, p) + xlogy(1 - p, 1 - p))


def predictive_mean(P: np.ndarray) -> np.ndarray:
    return P.mean(axis=0)


def predictive_entropy(P: np.ndarray) -> np.ndarray:
    """Total uncertainty H[E_s p_s]."""
    return binary_entropy(predictive_mean(P))


def expected_entropy(P: np.ndarray) -> np.ndarray:
    """Aleatoric uncertainty E_s H[p_s]."""
    return binary_entropy(P).mean(axis=0)


def mutual_information(P: np.ndarray) -> np.ndarray:
    """Epistemic uncertainty I[y; θ] = H[E_s p_s] - E_s H[p_s] (clipped at 0 for S = 1)."""
    return np.maximum(predictive_entropy(P) - expected_entropy(P), 0.0)


def predictive_std(P: np.ndarray) -> np.ndarray:
    return P.std(axis=0)


def decompose(P: np.ndarray) -> dict[str, np.ndarray]:
    """Return mean probability and the three uncertainty scores used for ranking."""
    return {
        "mean": predictive_mean(P),
        "entropy": predictive_entropy(P),
        "aleatoric": expected_entropy(P),
        "epistemic": mutual_information(P),
        "std": predictive_std(P),
    }


# --------------------------------------------------------------------------------------------
# Split-conformal prediction for binary labels (per task = Mondrian by task)
# --------------------------------------------------------------------------------------------


@dataclass
class ConformalResult:
    coverage: float
    avg_set_size: float
    frac_singleton: float
    frac_empty: float
    coverage_pos: float
    coverage_neg: float
    quantile: float | tuple[float, float]


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected (1 - alpha) quantile of calibration nonconformity scores."""
    n = len(scores)
    if n == 0:
        return 1.0
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def split_conformal_binary(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    p_test: np.ndarray,
    *,
    alpha: float = 0.1,
    class_conditional: bool = False,
) -> tuple[np.ndarray, float | tuple[float, float]]:
    """Prediction sets for one task.

    Nonconformity for label ``y`` is ``1 - p_y`` with ``p_1 = p`` and ``p_0 = 1 - p``.
    Returns a boolean array ``(N_test, 2)`` whose columns indicate whether label 0 / label 1
    is in the set, and the calibrated quantile(s). ``class_conditional=True`` calibrates a
    separate quantile per true class (Mondrian by class), which protects coverage of the rare
    active class under heavy imbalance.
    """
    p_cal, y_cal, p_test = (np.asarray(a, dtype=np.float64) for a in (p_cal, y_cal, p_test))
    s_cal = np.where(y_cal == 1, 1 - p_cal, p_cal)  # 1 - p_y
    s_test_pos, s_test_neg = 1 - p_test, p_test

    if class_conditional:
        q_pos = conformal_quantile(s_cal[y_cal == 1], alpha)
        q_neg = conformal_quantile(s_cal[y_cal == 0], alpha)
        sets = np.stack([s_test_neg <= q_neg, s_test_pos <= q_pos], axis=1)
        return sets, (q_neg, q_pos)

    q = conformal_quantile(s_cal, alpha)
    sets = np.stack([s_test_neg <= q, s_test_pos <= q], axis=1)
    return sets, q


def conformal_metrics(
    sets: np.ndarray, y_test: np.ndarray, quantile: float | tuple[float, float]
) -> ConformalResult:
    y = np.asarray(y_test).astype(int)
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(axis=1)
    pos, neg = y == 1, y == 0
    return ConformalResult(
        coverage=float(covered.mean()),
        avg_set_size=float(size.mean()),
        frac_singleton=float((size == 1).mean()),
        frac_empty=float((size == 0).mean()),
        coverage_pos=float(covered[pos].mean()) if pos.any() else float("nan"),
        coverage_neg=float(covered[neg].mean()) if neg.any() else float("nan"),
        quantile=quantile,
    )
