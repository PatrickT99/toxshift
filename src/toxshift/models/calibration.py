"""Post-hoc temperature scaling (Guo et al., 2017) for masked multi-label logits.

Serves as the control that any uncertainty method must beat: it fixes calibration on the
validation distribution without changing the ranking of predictions, and gives no
epistemic signal for novel chemistry.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, xlogy


def masked_nll(logits: np.ndarray, y: np.ndarray) -> float:
    mask = ~np.isnan(y)
    p = np.clip(expit(logits[mask]), 1e-7, 1 - 1e-7)
    t = y[mask]
    return float(-np.mean(xlogy(t, p) + xlogy(1 - t, 1 - p)))


def fit_temperature(
    logits_val: np.ndarray, y_val: np.ndarray, *, per_task: bool = True
) -> np.ndarray:
    """Return temperature(s) minimising validation NLL: shape ``(K,)`` or ``(1,)``."""
    logits_val = np.asarray(logits_val, dtype=np.float64)

    def solve(lg, y):
        res = minimize_scalar(
            lambda log_t: masked_nll(lg / np.exp(log_t), y),
            bounds=(np.log(0.05), np.log(20.0)),
            method="bounded",
        )
        return float(np.exp(res.x))

    if not per_task:
        return np.array([solve(logits_val, y_val)])
    return np.array([solve(logits_val[:, [k]], y_val[:, [k]]) for k in range(y_val.shape[1])])


def apply_temperature(logits: np.ndarray, temperature: np.ndarray) -> np.ndarray:
    return np.asarray(logits, dtype=np.float64) / np.asarray(temperature)[None, :]
