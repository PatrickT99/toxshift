import numpy as np
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from toxshift.evaluation import (
    aurc,
    ece,
    error_detection_auroc,
    per_task_metrics,
    selective_metrics,
)
from toxshift.models.laplace import LastLayerLaplace
from toxshift.uncertainty import (
    conformal_metrics,
    decompose,
    mutual_information,
    split_conformal_binary,
)


def _toy_binary(n=2000, d=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    w = rng.standard_normal(d)
    y = (rng.random(n) < expit(X @ w + 0.3)).astype(float)
    return X, y, w


# ---------------------------------------------------------------- uncertainty decomposition


def test_mutual_information_is_zero_for_deterministic_model():
    P = np.random.default_rng(0).random((1, 50, 3)).astype(np.float32)
    assert np.allclose(mutual_information(P), 0.0)


def test_disagreement_raises_epistemic_uncertainty():
    agree = np.full((10, 1, 1), 0.5)
    disagree = np.array([[[0.01]], [[0.99]]] * 5)
    assert mutual_information(disagree)[0, 0] > mutual_information(agree)[0, 0] + 0.5


def test_decompose_identity():
    P = np.random.default_rng(1).random((20, 30, 4))
    d = decompose(P)
    assert np.allclose(d["entropy"], d["aleatoric"] + d["epistemic"], atol=1e-6)


# ---------------------------------------------------------------- Laplace


def test_laplace_variance_shrinks_with_more_data_and_grows_off_distribution():
    X, y, _ = _toy_binary(n=4000)
    lr = LogisticRegression(C=10.0, max_iter=2000).fit(X, y)
    W, b = lr.coef_, lr.intercept_
    Y = y[:, None]

    small = LastLayerLaplace(prior_precision=1.0).fit(X[:200], Y[:200], W, b)
    large = LastLayerLaplace(prior_precision=1.0).fit(X, Y, W, b)
    _, var_small = small.logit_moments(X[:100])
    _, var_large = large.logit_moments(X[:100])
    assert var_large.mean() < var_small.mean()

    far = X[:100] * 8.0  # far from the training data
    _, var_far = large.logit_moments(far)
    assert var_far.mean() > var_large.mean()


def test_laplace_mean_matches_map_and_samples_are_valid():
    X, y, _ = _toy_binary(n=1000)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
    la = LastLayerLaplace().fit(X, y[:, None], lr.coef_, lr.intercept_)
    mean, var = la.logit_moments(X)
    assert np.allclose(mean[:, 0], lr.decision_function(X), atol=1e-6)
    assert (var > 0).all()
    P = la.predict_samples(X, n_samples=50, seed=0)
    assert P.shape == (50, len(X), 1)
    assert (P >= 0).all() and (P <= 1).all()
    assert la.lambda_.shape == (1,) and np.isfinite(la.log_evidence_).all()


def test_laplace_handles_missing_labels():
    X, y, _ = _toy_binary(n=500)
    Y = np.stack([y, y], axis=1)
    Y[::2, 1] = np.nan
    lr = LogisticRegression(max_iter=2000).fit(X, y)
    la = LastLayerLaplace(prior_precision=1.0).fit(
        X, Y, np.vstack([lr.coef_] * 2), lr.intercept_.repeat(2)
    )
    _, var = la.logit_moments(X)
    assert (var[:, 1] >= var[:, 0]).all()  # task with half the labels is less certain


# ---------------------------------------------------------------- conformal


@pytest.mark.parametrize("class_conditional", [False, True])
def test_split_conformal_coverage_on_exchangeable_data(class_conditional):
    rng = np.random.default_rng(0)
    n = 4000
    p_true = rng.beta(2, 5, size=n)
    y = (rng.random(n) < p_true).astype(float)
    p_hat = np.clip(p_true + rng.normal(0, 0.1, n), 0.01, 0.99)
    cal, test = slice(0, 2000), slice(2000, None)
    sets, q = split_conformal_binary(
        p_hat[cal], y[cal], p_hat[test], alpha=0.1, class_conditional=class_conditional
    )
    r = conformal_metrics(sets, y[test], q)
    assert 0.88 <= r.coverage <= 0.94
    if class_conditional:
        assert r.coverage_pos >= 0.86 and r.coverage_neg >= 0.86
    assert 0 <= r.frac_empty <= 1 and 1 <= r.avg_set_size <= 2 or r.frac_empty > 0


def test_conformal_empty_calibration_gives_full_sets():
    sets, q = split_conformal_binary(np.array([]), np.array([]), np.array([0.2, 0.9]), alpha=0.1)
    assert sets.all() and q == 1.0


# ---------------------------------------------------------------- metrics


def test_ece_zero_for_perfectly_calibrated_bins():
    p = np.repeat([0.1, 0.5, 0.9], 1000)
    rng = np.random.default_rng(0)
    y = (rng.random(len(p)) < p).astype(float)
    assert ece(y, p, n_bins=10) < 0.03


def test_aurc_prefers_informative_uncertainty():
    rng = np.random.default_rng(0)
    err = (rng.random(1000) < 0.3).astype(float)
    informative = err + rng.normal(0, 0.1, 1000)
    random_u = rng.random(1000)
    assert aurc(informative, err) < aurc(random_u, err)
    # predicting 0.4 everywhere -> errors are exactly the positives
    assert error_detection_auroc(err, np.full(1000, 0.4), informative) > 0.95


def test_per_task_and_selective_metrics_handle_masks():
    rng = np.random.default_rng(0)
    Y = rng.integers(0, 2, size=(300, 2)).astype(float)
    Y[:50, 0] = np.nan
    P = rng.random((8, 300, 2))
    d = decompose(P)
    tbl = per_task_metrics(Y, d["mean"], ["a", "b"])
    assert tbl.loc[0, "n"] == 250 and tbl.loc[1, "n"] == 300
    sel = selective_metrics(Y, d["mean"], d["epistemic"], coverages=(1.0, 0.5))
    assert set(sel) >= {"aurc_nll", "error_auroc", "roc_auc@1.0", "roc_auc@0.5"}
