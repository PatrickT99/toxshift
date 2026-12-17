"""Discrimination, probabilistic-quality and selective-prediction metrics for masked
multi-label predictions.

Conventions
-----------
``Y``  : (N, K) labels with NaN for unobserved entries.
``p``  : (N, K) predicted positive-class probabilities (predictive mean).
``u``  : (N, K) uncertainty scores (higher = less confident).
Pooled metrics flatten all observed (compound, task) pairs; per-task metrics are also provided.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-7


def _safe_auc(fn, y: np.ndarray, s: np.ndarray) -> float:
    if len (y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(fn(y, s))


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    return _safe_auc(roc_auc_score, y, p)


def pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    return _safe_auc(average_precision_score, y, p)


def nll(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(xlogy(y, p) + xlogy(1 - y, 1 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def reliability_curve(
    y: np.ndarray, p: np.ndarray, *, n_bins: int = 15, kind: str = "positive"
) -> pd.DataFrame:
    """Binned calibration data.

    kind="positive"   : bin by predicted P(active); compare with observed active rate.
                        The natural view for an imbalanced binary assay.
    kind="confidence" : bin by max(p, 1-p); compare with accuracy of the arg-max label
                        (the Guo et al. convention).
    """
    if kind == "positive":
        conf, correct = p, y
    elif kind == "confidence":
        conf, correct = np.maximum(p, 1 - p), ((p >= 0.5) == (y == 1)).astype(float)
    else:
        raise ValueError(kind)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append(
            {
                "bin_lower": edges[b],
                "bin_upper": edges[b + 1],
                "count": int(m.sum()),
                "mean_pred": float(conf[m].mean()) if m.any() else np.nan,
                "mean_obs": float(correct[m].mean()) if m.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def ece(y: np.ndarray, p: np.ndarray, *, n_bins: int = 15, kind: str = "positive") -> float:
    """Expected calibration error: count-weighted mean |mean_pred - mean_obs| over bins."""
    rc = reliability_curve(y, p, n_bins=n_bins, kind=kind)
    rc = rc[rc["count"] > 0]
    w = rc["count"] / rc["count"].sum()
    return float(np.sum(w * np.abs(rc["mean_pred"] - rc["mean_obs"])))


def observed_pairs(Y: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Flatten ``Y`` and any aligned (N, K) arrays over observed entries.

    Returns ``(y, task_index, *flattened_arrays)``.
    """
    mask = ~np.isnan(Y)
    task_idx = np.broadcast_to(np.arange(Y.shape[1]), Y.shape)[mask]
    return (Y[mask], task_idx, *[np.asarray(a)[mask] for a in arrays])


def per_task_metrics(Y: np.ndarray, p: np.ndarray, tasks: list[str]) -> pd.DataFrame:
    rows = []
    for k, t in enumerate(tasks):
        m = ~np.isnan(Y[:, k])
        yk, pk = Y[m, k], p[m, k]
        rows.append(
            {
                "task": t,
                "n": int(m.sum()),
                "pos_rate": float(yk.mean()) if m.any() else np.nan,
                "roc_auc": roc_auc(yk, pk),
                "pr_auc": pr_auc(yk, pk),
                "nll": nll(yk, pk),
                "brier": brier(yk, pk),
                "ece": ece(yk, pk),
            }
        )
    return pd.DataFrame(rows)


def pooled_metrics(Y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y, _, pf = observed_pairs(Y, p)
    return {
        "nll": nll(y, pf),
        "brier": brier(y, pf),
        "ece": ece(y, pf),
        "ece_confidence": ece(y, pf, kind="confidence"),
    }


# --------------------------------------------------------------------------------------------
# Selective prediction
# --------------------------------------------------------------------------------------------


def risk_coverage_curve(u: np.ndarray, risk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort by increasing uncertainty; return (coverage, cumulative mean risk)."""
    order = np.argsort(u, kind="stable")
    cum_risk = np.cumsum(risk[order]) / np.arange(1, len(u) + 1)
    coverage = np.arange(1, len(u) + 1) / len(u)
    return coverage, cum_risk


def aurc(u: np.ndarray, risk: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    cov, r = risk_coverage_curve(u, risk)
    return float(np.trapezoid(r, cov))


def excess_aurc(u: np.ndarray, risk: np.ndarray) -> float:
    """AURC minus the AURC of an oracle that ranks by the realised risk itself."""
    return aurc(u, risk) - aurc(risk, risk)


def selective_roc_auc(
    y: np.ndarray, p: np.ndarray, u: np.ndarray, coverages: tuple[float, ...]
) -> dict[float, float]:
    """ROC-AUC on the most-confident fraction of predictions at each coverage level."""
    order = np.argsort(u, kind="stable")
    out = {}
    for c in coverages:
        keep = order[: max(2, round(c * len(order)))]
        out[c] = roc_auc(y[keep], p[keep])
    return out


def error_detection_auroc(y: np.ndarray, p: np.ndarray, u: np.ndarray) -> float:
    """How well the uncertainty score separates misclassified from correct predictions."""
    is_error = ((p >= 0.5) != (y == 1)).astype(int)
    return _safe_auc(roc_auc_score, is_error, u)


def selective_metrics(
    Y: np.ndarray,
    p: np.ndarray,
    u: np.ndarray,
    *,
    coverages: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.5),
) -> dict[str, float]:
    """Pooled selective-prediction summary for one uncertainty score."""
    y, _, pf, uf = observed_pairs(Y, p, u)
    pf_c = np.clip(pf, EPS, 1 - EPS)
    per_sample_nll = -(xlogy(y, pf_c) + xlogy(1 - y, 1 - pf_c))
    per_sample_err = ((pf >= 0.5) != (y == 1)).astype(float)
    out = {
        "aurc_nll": aurc(uf, per_sample_nll),
        "eaurc_nll": excess_aurc(uf, per_sample_nll),
        "aurc_err": aurc(uf, per_sample_err),
        "eaurc_err": excess_aurc(uf, per_sample_err),
        "error_auroc": error_detection_auroc(y, pf, uf),
    }
    for c, v in selective_roc_auc(y, pf, uf, coverages).items():
        out[f"roc_auc@{c:.1f}"] = v
    return out
