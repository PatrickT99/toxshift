"""Train and evaluate every model on every split and seed.

Writes
------
results/predictions/{split}_seed{k}.npz   probability samples per method (valid + test)
results/metrics_per_task.csv              discrimination/calibration per task
results/metrics_pooled.csv                pooled calibration + mean AUCs
results/metrics_selective.csv             risk-coverage / error detection per uncertainty score
results/metrics_conformal.csv             split-conformal coverage and set size
results/training_log.json                 epochs, validation loss, Laplace prior precisions
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit

from toxshift.config import PROCESSED_DIR, RESULTS_DIR, SPLITS_DIR, TASKS
from toxshift.evaluation import (
    per_task_metrics,
    pooled_metrics,
    selective_metrics,
)
from toxshift.features import nearest_train_similarity
from toxshift.models import (
    LastLayerLaplace,
    MLPConfig,
    apply_temperature,
    extract_features,
    fit_logreg,
    fit_rf,
    fit_temperature,
    last_layer_params,
    predict_logits,
    predict_logreg,
    predict_rf,
    train_mlp,
)
from toxshift.splits import Split
from toxshift.uncertainty import (
    conformal_metrics,
    decompose,
    split_conformal_binary,
)

log = logging.getLogger("run_benchmark")

SAMPLING_METHODS = {"rf", "mc_dropout", "ensemble", "laplace"}


def load_config(path: Path, quick: bool) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if quick:
        cfg["mlp"]["max_epochs"] = 5
        cfg["ensemble_size"] = 2
        cfg["mc_dropout_samples"] = 5
        cfg["laplace_samples"] = 10
        cfg["rf"]["n_estimators"] = 20
    return cfg


def run_one(
    split: Split, X: np.ndarray, Y: np.ndarray, cfg: dict
) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """Fit all methods for one split/seed. Returns {method: {"valid": P, "test": P}} and a log."""
    X_tr, Y_tr = X[split.train], Y[split.train]
    X_va, Y_va = X[split.valid], Y[split.valid]
    X_te = X[split.test]
    seed = split.seed
    preds: dict[str, dict[str, np.ndarray]] = {}
    info: dict = {}

    t0 = time.time()
    lr = fit_logreg(X_tr, Y_tr, C=cfg["logreg"]["C"], seed=seed)
    preds["logreg"] = {"valid": predict_logreg(lr, X_va), "test": predict_logreg(lr, X_te)}
    log.info("  logreg done (%.0fs)", time.time() - t0)

    t0 = time.time()
    rf = fit_rf(X_tr, Y_tr, seed=seed, **cfg["rf"])
    preds["rf"] = {"valid": predict_rf(rf, X_va), "test": predict_rf(rf, X_te)}
    log.info("  rf done (%.0fs)", time.time() - t0)

    mlp_cfg = MLPConfig(**{**cfg["mlp"], "hidden": tuple(cfg["mlp"]["hidden"])})
    member_logits = {"valid": [], "test": []}
    info["members"] = []
    for m in range(cfg["ensemble_size"]):
        t0 = time.time()
        model, summary = train_mlp(
            X_tr, Y_tr, X_va, Y_va, mlp_cfg, seed=1000 * seed + m, device=cfg["device"]
        )
        lv, lt = predict_logits(model, X_va), predict_logits(model, X_te)
        member_logits["valid"].append(lv)
        member_logits["test"].append(lt)
        info["members"].append(
            {
                "member": m,
                "epochs": summary["epochs_run"],
                "best_val_loss": summary["best_val_loss"],
            }
        )
        log.info(
            "  mlp member %d: %d epochs, val loss %.4f (%.0fs)",
            m,
            summary["epochs_run"],
            summary["best_val_loss"],
            time.time() - t0,
        )

        if m == 0:
            preds["mlp"] = {"valid": expit(lv), "test": expit(lt)}

            temp = fit_temperature(lv[0], Y_va, per_task=True)
            preds["mlp_temp"] = {
                "valid": expit(apply_temperature(lv, temp)),
                "test": expit(apply_temperature(lt, temp)),
            }
            info["temperature"] = temp.tolist()

            T = cfg["mc_dropout_samples"]
            mc = {
                part: predict_logits(model, Xp, mc_dropout=True, n_samples=T, seed=seed)
                for part, Xp in (("valid", X_va), ("test", X_te))
            }
            preds["mc_dropout"] = {part: expit(lg) for part, lg in mc.items()}

            t0 = time.time()
            W, b = last_layer_params(model)
            la = LastLayerLaplace().fit(extract_features(model, X_tr), Y_tr, W, b)
            S = cfg["laplace_samples"]
            preds["laplace"] = {
                "valid": la.predict_samples(extract_features(model, X_va), n_samples=S, seed=seed),
                "test": la.predict_samples(extract_features(model, X_te), n_samples=S, seed=seed),
            }
            info["laplace_prior_precision"] = la.lambda_.tolist()
            log.info("  laplace done (%.0fs); prior precisions %s", time.time() - t0, la.lambda_)

    preds["ensemble"] = {k: expit(np.concatenate(v, axis=0)) for k, v in member_logits.items()}
    return preds, info


def evaluate(
    preds: dict[str, dict[str, np.ndarray]],
    Y_va: np.ndarray,
    Y_te: np.ndarray,
    cfg: dict,
    meta: dict,
) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {"per_task": [], "pooled": [], "selective": [], "conformal": []}
    alpha = cfg["conformal_alpha"]
    coverages = tuple(cfg["selective_coverages"])

    for method, P in preds.items():
        d_te = decompose(P["test"])
        p_te, p_va = d_te["mean"], P["valid"].mean(axis=0)

        pt = per_task_metrics(Y_te, p_te, TASKS)
        pt.insert(0, "method", method)
        for key, val in meta.items():
            pt.insert(0, key, val)
        rows["per_task"].extend(pt.to_dict("records"))

        pooled = pooled_metrics(Y_te, p_te)
        pooled |= {
            "mean_roc_auc": float(pt["roc_auc"].mean()),
            "mean_pr_auc": float(pt["pr_auc"].mean()),
            "n_samples": int(P["test"].shape[0]),
        }
        rows["pooled"].append({**meta, "method": method, **pooled})

        scores = ["entropy"] + (["epistemic", "std"] if method in SAMPLING_METHODS else [])
        for score in scores:
            sel = selective_metrics(Y_te, p_te, d_te[score], coverages=coverages)
            rows["selective"].append({**meta, "method": method, "score": score, **sel})

        for class_conditional in (False, True):
            per_task = []
            for k, task in enumerate(TASKS):
                m_va, m_te = ~np.isnan(Y_va[:, k]), ~np.isnan(Y_te[:, k])
                sets, q = split_conformal_binary(
                    p_va[m_va, k],
                    Y_va[m_va, k],
                    p_te[m_te, k],
                    alpha=alpha,
                    class_conditional=class_conditional,
                )
                r = conformal_metrics(sets, Y_te[m_te, k], q)
                per_task.append(
                    {
                        **meta,
                        "method": method,
                        "class_conditional": class_conditional,
                        "task": task,
                        "coverage": r.coverage,
                        "coverage_pos": r.coverage_pos,
                        "coverage_neg": r.coverage_neg,
                        "avg_set_size": r.avg_set_size,
                        "frac_singleton": r.frac_singleton,
                        "frac_empty": r.frac_empty,
                    }
                )
            rows["conformal"].extend(per_task)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--splits", nargs="*")
    parser.add_argument("--quick", action="store_true", help="tiny settings for a smoke test")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    cfg = load_config(args.config, args.quick)
    seeds = args.seeds if args.seeds else cfg["seeds"]
    splits = args.splits if args.splits else cfg["splits"]

    data = np.load(PROCESSED_DIR / "tox21.npz", allow_pickle=True)
    X, Y = data["X"], data["Y"]

    out = args.out
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    all_rows: dict[str, list[dict]] = {
        k: [] for k in ("per_task", "pooled", "selective", "conformal")
    }
    training_log: dict[str, dict] = {}

    for split_name in splits:
        for seed in seeds:
            split = Split.load(SPLITS_DIR / f"{split_name}_seed{seed}.json")
            log.info("=== split=%s seed=%d sizes=%s", split_name, seed, split.sizes())
            preds, info = run_one(split, X, Y, cfg)
            Y_va, Y_te = Y[split.valid], Y[split.test]

            np.savez_compressed(
                out / "predictions" / f"{split_name}_seed{seed}.npz",
                Y_valid=Y_va,
                Y_test=Y_te,
                valid_idx=split.valid,
                test_idx=split.test,
                sim_valid=nearest_train_similarity(X[split.valid], X[split.train]),
                sim_test=nearest_train_similarity(X[split.test], X[split.train]),
                **{f"{m}__{part}": P for m, parts in preds.items() for part, P in parts.items()},
            )
            meta = {"split": split_name, "seed": seed}
            rows = evaluate(preds, Y_va, Y_te, cfg, meta)
            for k, all_rows_for_key in all_rows.items():
                all_rows_for_key.extend(rows[k])
            training_log[f"{split_name}_seed{seed}"] = info

            pooled = pd.DataFrame(rows["pooled"]).set_index("method")
            log.info(
                "\n%s",
                pooled[["mean_roc_auc", "mean_pr_auc", "nll", "ece"]].round(4).to_string(),
            )

    for k, rows in all_rows.items():
        pd.DataFrame(rows).to_csv(out / f"metrics_{k}.csv", index=False)
    (out / "training_log.json").write_text(json.dumps(training_log, indent=2), encoding="utf-8")
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    log.info("Wrote results to %s", out)


if __name__ == "__main__":
    main()
