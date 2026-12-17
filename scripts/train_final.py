"""Train the deployable model bundle used by the Streamlit demo.

Fits a deep ensemble (+ last-layer Laplace on member 0) on the scaffold-split training set,
calibrates per-assay conformal quantiles on the validation set, and stores the training
fingerprints so the app can compute an applicability-domain score for new molecules.

Writes models/final/bundle.pt
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.special import expit

from toxshift.config import PROCESSED_DIR, PROJECT_ROOT, SPLITS_DIR, TASKS
from toxshift.features import nearest_train_similarity
from toxshift.models import (
    LastLayerLaplace,
    MLPConfig,
    extract_features,
    last_layer_params,
    predict_logits,
    train_mlp,
)
from toxshift.splits import Split
from toxshift.uncertainty import conformal_quantile

log = logging.getLogger("train_final")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--split", default="scaffold_seed0")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "models" / "final")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    mlp_cfg = MLPConfig(**{**cfg["mlp"], "hidden": tuple(cfg["mlp"]["hidden"])})
    data = np.load(PROCESSED_DIR / "tox21.npz", allow_pickle=True)
    X, Y = data["X"], data["Y"]
    split = Split.load(SPLITS_DIR / f"{args.split}.json")
    X_tr, Y_tr, X_va, Y_va = X[split.train], Y[split.train], X[split.valid], Y[split.valid]

    members, logits_va = [], []
    laplace = None
    for m in range(cfg["ensemble_size"]):
        model, summary = train_mlp(X_tr, Y_tr, X_va, Y_va, mlp_cfg, seed=m, device="cpu")
        log.info(
            "member %d: %d epochs, val loss %.4f",
            m,
            summary["epochs_run"],
            summary["best_val_loss"],
        )
        members.append({k: v.cpu() for k, v in model.state_dict().items()})
        logits_va.append(predict_logits(model, X_va)[0])
        if m == 0:
            W, b = last_layer_params(model)
            laplace = LastLayerLaplace().fit(extract_features(model, X_tr), Y_tr, W, b)

    # Mondrian (class-conditional) conformal quantiles on validation, from the ensemble mean.
    # Standard marginal quantiles cover actives only ~16 % of the time at 2-16 % prevalence.
    p_va = expit(np.stack(logits_va)).mean(axis=0)
    alpha = cfg["conformal_alpha"]
    q = np.empty((len(TASKS), 2))  # [:, 0] -> inactive class, [:, 1] -> active class
    for k in range(len(TASKS)):
        mask = ~np.isnan(Y_va[:, k])
        y, p = Y_va[mask, k], p_va[mask, k]
        q[k, 0] = conformal_quantile(p[y == 0], alpha)
        q[k, 1] = conformal_quantile(1 - p[y == 1], alpha)

    # Reference distribution of nearest-neighbour similarity for in-domain compounds
    sim_va = nearest_train_similarity(X_va, X_tr)

    bundle = {
        "tasks": TASKS,
        "mlp_config": cfg["mlp"],
        "in_dim": int(X.shape[1]),
        "members": members,
        "laplace": {"W": laplace.W_, "L": laplace.L_, "lambda": laplace.lambda_},
        "conformal_alpha": alpha,
        "conformal_quantiles": q,
        "train_fingerprints": np.packbits(X_tr, axis=1),
        "train_smiles": data["smiles"][split.train],
        "valid_nn_similarity": sim_va,
        "split": args.split,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, args.out / "bundle.pt")
    log.info("Saved %s", args.out / "bundle.pt")


if __name__ == "__main__":
    main()
