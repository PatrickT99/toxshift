"""Aggregate benchmark results into tables (markdown) and figures.

Reads results/metrics_*.csv and results/predictions/*.npz, writes
results/tables/*.md and results/figures/*.{png,pdf}.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import spearmanr

from toxshift.config import RESULTS_DIR
from toxshift.evaluation import (
    observed_pairs,
    reliability_curve,
    risk_coverage_curve,
    roc_auc,
)
from toxshift.uncertainty import decompose

METHOD_ORDER = ["logreg", "rf", "mlp", "mlp_temp", "mc_dropout", "laplace", "ensemble"]
METHOD_LABEL = {
    "logreg": "Logistic regression",
    "rf": "Random forest",
    "mlp": "MLP",
    "mlp_temp": "MLP + temperature",
    "mc_dropout": "MC dropout",
    "laplace": "Last-layer Laplace",
    "ensemble": "Deep ensemble",
}
COLORS = dict(zip(METHOD_ORDER, plt.cm.tab10.colors, strict=False))
SAMPLING = {"rf", "mc_dropout", "laplace", "ensemble"}
SPLIT_LABEL = {"random": "Random split", "scaffold": "Scaffold split"}
EPS = 1e-7


def fmt(mean: float, sd: float, nd: int = 3) -> str:
    return f"{mean:.{nd}f} ± {sd:.{nd}f}"


def agg(df: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    g = df.groupby(by)[cols]
    means = g.mean()
    stds = g.std(ddof=1)
    return means.join(stds, suffixes=("", "_sd")).join(g.size().rename("n_seeds"))


def table_headline(pooled: pd.DataFrame) -> str:
    cols = ["mean_roc_auc", "mean_pr_auc", "nll", "ece"]
    a = agg(pooled, ["method", "split"], cols)
    lines = [
        "| Model | Split | ROC-AUC ↑ | PR-AUC ↑ | NLL ↓ | ECE ↓ |",
        "|---|---|---|---|---|---|",
    ]
    for m in METHOD_ORDER:
        for s in ("random", "scaffold"):
            if (m, s) not in a.index:
                continue
            r = a.loc[(m, s)]
            lines.append(
                f"| {METHOD_LABEL[m]} | {s} | {fmt(r.mean_roc_auc, r.mean_roc_auc_sd)} | "
                f"{fmt(r.mean_pr_auc, r.mean_pr_auc_sd)} | {fmt(r.nll, r.nll_sd)} | "
                f"{fmt(r.ece, r.ece_sd)} |"
            )
    return "\n".join(lines)


def table_shift_delta(pooled: pd.DataFrame) -> str:
    a = agg(pooled, ["method", "split"], ["mean_roc_auc", "ece", "nll"])
    lines = [
        "| Model | ΔROC-AUC (scaffold − random) | ΔECE | ΔNLL |",
        "|---|---|---|---|",
    ]
    for m in METHOD_ORDER:
        if (m, "random") not in a.index or (m, "scaffold") not in a.index:
            continue
        r, s = a.loc[(m, "random")], a.loc[(m, "scaffold")]
        lines.append(
            f"| {METHOD_LABEL[m]} | {s.mean_roc_auc - r.mean_roc_auc:+.3f} | "
            f"{s.ece - r.ece:+.3f} | {s.nll - r.nll:+.3f} |"
        )
    return "\n".join(lines)


def table_selective(sel: pd.DataFrame, split: str) -> str:
    d = sel[sel.split == split]
    cols = ["aurc_nll", "eaurc_nll", "error_auroc", "roc_auc@1.0", "roc_auc@0.8", "roc_auc@0.5"]
    a = agg(d, ["method", "score"], cols)
    lines = [
        (
            f"Split: **{split}**. Ranking score: entropy = total predictive entropy; "
            "epistemic = mutual information (sampling methods only)."
        ),
        "",
        (
            "| Model | Score | AURC (NLL) ↓ | E-AURC ↓ | Error-detect AUROC ↑ | "
            "ROC-AUC @100 % | @80 % | @50 % |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in METHOD_ORDER:
        for score in ("entropy", "epistemic"):
            if (m, score) not in a.index:
                continue
            r = a.loc[(m, score)]
            lines.append(
                f"| {METHOD_LABEL[m]} | {score} | {fmt(r.aurc_nll, r.aurc_nll_sd)} | "
                f"{fmt(r.eaurc_nll, r.eaurc_nll_sd)} | {fmt(r.error_auroc, r.error_auroc_sd)} | "
                f"{r['roc_auc@1.0']:.3f} | {r['roc_auc@0.8']:.3f} | {r['roc_auc@0.5']:.3f} |"
            )
    return "\n".join(lines)


def table_conformal(conf: pd.DataFrame, alpha: float) -> str:
    cols = ["coverage", "coverage_pos", "coverage_neg", "avg_set_size"]
    per_run = conf.groupby(["method", "split", "class_conditional", "seed"])[cols].mean()
    a = agg(per_run.reset_index(), ["method", "split", "class_conditional"], cols)
    lines = [
        f"Nominal coverage 1 − α = {1 - alpha:.2f}. Values are means over assays and seeds.",
        "",
        (
            "| Model | Split | Mondrian by class | Coverage | Coverage (actives) | "
            "Coverage (inactives) | Avg set size |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for m in METHOD_ORDER:
        for s in ("random", "scaffold"):
            for cc in (False, True):
                if (m, s, cc) not in a.index:
                    continue
                r = a.loc[(m, s, cc)]
                lines.append(
                    f"| {METHOD_LABEL[m]} | {s} | {'yes' if cc else 'no'} | "
                    f"{fmt(r.coverage, r.coverage_sd)} | "
                    f"{fmt(r.coverage_pos, r.coverage_pos_sd)} | "
                    f"{fmt(r.coverage_neg, r.coverage_neg_sd)} | "
                    f"{fmt(r.avg_set_size, r.avg_set_size_sd, 2)} |"
                )
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------
# Figures built from saved predictions
# ------------------------------------------------------------------------------------------


def load_predictions(pred_dir: Path) -> list[dict]:
    runs = []
    for f in sorted(pred_dir.glob("*.npz")):
        split, seed = f.stem.rsplit("_seed", 1)
        with np.load(f, allow_pickle=True) as z:
            runs.append({"split": split, "seed": int(seed), **{k: z[k] for k in z.files}})
    return runs


def pooled_pairs(runs: list[dict], split: str, method: str, score: str):
    """Concatenate observed (y, p, u, nn_similarity) pairs over seeds for one split/method."""
    ys, ps, us, sims = [], [], [], []
    for r in runs:
        if r["split"] != split or f"{method}__test" not in r:
            continue
        d = decompose(r[f"{method}__test"])
        Y = r["Y_test"]
        sim = np.broadcast_to(r["sim_test"][:, None], Y.shape)
        y, _, p, u, s = observed_pairs(Y, d["mean"], d[score], sim)
        ys.append(y), ps.append(p), us.append(u), sims.append(s)
    if not ys:
        return None
    return (np.concatenate(a) for a in (ys, ps, us, sims))


def fig_discrimination(pooled: pd.DataFrame, out: Path) -> None:
    a = agg(pooled, ["method", "split"], ["mean_roc_auc"])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(METHOD_ORDER))
    w = 0.38
    for i, s in enumerate(("random", "scaffold")):
        means = [
            a.loc[(m, s), "mean_roc_auc"] if (m, s) in a.index else np.nan for m in METHOD_ORDER
        ]
        sds = [a.loc[(m, s), "mean_roc_auc_sd"] if (m, s) in a.index else 0 for m in METHOD_ORDER]
        ax.bar(x + (i - 0.5) * w, means, w, yerr=sds, capsize=3, label=SPLIT_LABEL[s], alpha=0.85)
    ax.set_xticks(x, [METHOD_LABEL[m] for m in METHOD_ORDER], rotation=25, ha="right")
    ax.set_ylabel("Mean ROC-AUC (12 assays)")
    lo = np.nanmin(a["mean_roc_auc"]) - 0.05
    ax.set_ylim(max(0.5, lo), min(1.0, np.nanmax(a["mean_roc_auc"]) + 0.05))
    ax.legend(frameon=False)
    ax.set_title("H1: discrimination drops under scaffold shift")
    fig.tight_layout()
    fig.savefig(out / "fig1_discrimination.png", dpi=200)
    fig.savefig(out / "fig1_discrimination.pdf")
    plt.close(fig)


def fig_reliability(
    runs: list[dict], out: Path, methods=("mlp", "mlp_temp", "laplace", "ensemble")
):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    for ax, split in zip(axes, ("random", "scaffold"), strict=True):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        for m in methods:
            pairs = pooled_pairs(runs, split, m, "entropy")
            if pairs is None:
                continue
            y, p, _, _ = pairs
            rc = reliability_curve(y, p, n_bins=10)
            rc = rc[rc["count"] >= 20]
            ax.plot(rc.mean_pred, rc.mean_obs, "o-", ms=4, color=COLORS[m], label=METHOD_LABEL[m])
        ax.set_title(SPLIT_LABEL[split])
        ax.set_xlabel("Predicted P(active)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Observed active fraction")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("H2: reliability diagrams (pooled over assays and seeds)")
    fig.tight_layout()
    fig.savefig(out / "fig2_reliability.png", dpi=200)
    fig.savefig(out / "fig2_reliability.pdf")
    plt.close(fig)


def fig_risk_coverage(runs: list[dict], out: Path, split: str = "scaffold") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for m in METHOD_ORDER:
        score = "epistemic" if m in SAMPLING else "entropy"
        pairs = pooled_pairs(runs, split, m, score)
        if pairs is None:
            continue
        y, p, u, _ = pairs
        pc = np.clip(p, EPS, 1 - EPS)
        nll = -(xlogy(y, pc) + xlogy(1 - y, 1 - pc))
        cov, risk = risk_coverage_curve(u, nll)
        keep = cov >= 0.05
        axes[0].plot(cov[keep], risk[keep], color=COLORS[m], label=f"{METHOD_LABEL[m]} ({score})")

        order = np.argsort(u, kind="stable")
        covs = np.linspace(0.3, 1.0, 15)
        aucs = [
            roc_auc(y[order[: int(c * len(order))]], p[order[: int(c * len(order))]]) for c in covs
        ]
        axes[1].plot(covs, aucs, color=COLORS[m])
    axes[0].set_xlabel("Coverage (fraction of predictions kept)")
    axes[0].set_ylabel("Selective risk (mean NLL)")
    axes[0].set_title("Risk–coverage")
    axes[1].set_xlabel("Coverage")
    axes[1].set_ylabel("ROC-AUC on retained predictions")
    axes[1].set_title("Selective discrimination")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"H4: selective prediction under {SPLIT_LABEL[split].lower()}")
    fig.tight_layout()
    fig.savefig(out / "fig3_risk_coverage.png", dpi=200)
    fig.savefig(out / "fig3_risk_coverage.pdf")
    plt.close(fig)


def fig_applicability_domain(runs: list[dict], out: Path) -> pd.DataFrame:
    bins = np.array([0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0001])
    centers = 0.5 * (bins[1:] + bins[:-1])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))

    # (a) shift severity: distribution of nearest-neighbour similarity by split
    for split in ("random", "scaffold"):
        sims = [r["sim_test"] for r in runs if r["split"] == split]
        if sims:
            axes[0].hist(
                np.concatenate(sims), bins=30, alpha=0.6, density=True, label=SPLIT_LABEL[split]
            )
    axes[0].set_xlabel("Tanimoto similarity to nearest training compound")
    axes[0].set_ylabel("Density")
    axes[0].set_title("(a) Distance of test set to training")
    axes[0].legend(frameon=False, fontsize=8)

    rows = []
    for m in METHOD_ORDER:
        if m not in SAMPLING:
            continue
        pairs = pooled_pairs(runs, "scaffold", m, "epistemic")
        if pairs is None:
            continue
        y, p, u, sim = pairs
        pc = np.clip(p, EPS, 1 - EPS)
        nll = -(xlogy(y, pc) + xlogy(1 - y, 1 - pc))
        idx = np.clip(np.digitize(sim, bins[1:-1]), 0, len(centers) - 1)
        u_rel = u / max(u.mean(), EPS)  # methods differ in MI scale by 100x; show the trend shape
        u_bin = [
            u_rel[idx == b].mean() if (idx == b).sum() > 30 else np.nan for b in range(len(centers))
        ]
        nll_bin = [
            nll[idx == b].mean() if (idx == b).sum() > 30 else np.nan for b in range(len(centers))
        ]
        axes[1].plot(centers, u_bin, "o-", color=COLORS[m], label=METHOD_LABEL[m])
        axes[2].plot(centers, nll_bin, "o-", color=COLORS[m], label=METHOD_LABEL[m])
        rho_u = spearmanr(sim, u).statistic
        rho_nll = spearmanr(sim, nll).statistic
        rows.append(
            {"method": m, "spearman_epistemic_vs_sim": rho_u, "spearman_nll_vs_sim": rho_nll}
        )

    axes[1].axhline(1.0, color="grey", ls=":", lw=0.8)
    axes[1].set_xlabel("Nearest-neighbour Tanimoto similarity")
    axes[1].set_ylabel("Epistemic uncertainty (MI) / method mean")
    axes[1].set_title("(b) Does epistemic uncertainty track novelty?")
    axes[2].set_xlabel("Nearest-neighbour Tanimoto similarity")
    axes[2].set_ylabel("Mean NLL")
    axes[2].set_title("(c) Does error track novelty?")
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle("H3: applicability domain (scaffold split, pooled over seeds)")
    fig.tight_layout()
    fig.savefig(out / "fig4_applicability_domain.png", dpi=200)
    fig.savefig(out / "fig4_applicability_domain.pdf")
    plt.close(fig)
    return pd.DataFrame(rows)


def fig_conformal(conf: pd.DataFrame, alpha: float, out: Path) -> None:
    per_run = (
        conf.groupby(["method", "split", "class_conditional", "seed"])[
            ["coverage", "coverage_pos", "avg_set_size"]
        ]
        .mean()
        .reset_index()
    )
    a = agg(
        per_run,
        ["method", "split", "class_conditional"],
        ["coverage", "coverage_pos", "avg_set_size"],
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    x = np.arange(len(METHOD_ORDER))
    w = 0.38
    panels = (
        ("coverage", False, "(a) Marginal coverage, standard"),
        ("coverage_pos", False, "(b) Coverage on actives, standard"),
        ("coverage_pos", True, "(c) Coverage on actives, Mondrian (per class)"),
    )
    for ax, (col, cc, title) in zip(axes, panels, strict=True):
        for i, s in enumerate(("random", "scaffold")):
            key = [(m, s, cc) for m in METHOD_ORDER]
            means = [a.loc[k, col] if k in a.index else np.nan for k in key]
            sds = [a.loc[k, f"{col}_sd"] if k in a.index else 0 for k in key]
            ax.bar(
                x + (i - 0.5) * w, means, w, yerr=sds, capsize=3, label=SPLIT_LABEL[s], alpha=0.85
            )
        ax.axhline(1 - alpha, color="k", ls="--", lw=1, label=f"nominal {1 - alpha:.2f}")
        ax.set_xticks(x, [METHOD_LABEL[m] for m in METHOD_ORDER], rotation=30, ha="right")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("Empirical coverage")
    axes[2].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"H5: split-conformal coverage at α = {alpha:.2f}")
    fig.tight_layout()
    fig.savefig(out / "fig5_conformal.png", dpi=200)
    fig.savefig(out / "fig5_conformal.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # tables contain arrows / ± on Windows consoles
    res = args.results
    fig_dir, tab_dir = res / "figures", res / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    import yaml

    cfg = yaml.safe_load((res / "config_used.yaml").read_text(encoding="utf-8"))
    alpha = cfg["conformal_alpha"]

    pooled = pd.read_csv(res / "metrics_pooled.csv")
    sel = pd.read_csv(res / "metrics_selective.csv")
    conf = pd.read_csv(res / "metrics_conformal.csv")
    runs = load_predictions(res / "predictions")

    (tab_dir / "headline.md").write_text(table_headline(pooled), encoding="utf-8")
    (tab_dir / "shift_delta.md").write_text(table_shift_delta(pooled), encoding="utf-8")
    for split in pooled.split.unique():
        (tab_dir / f"selective_{split}.md").write_text(
            table_selective(sel, split), encoding="utf-8"
        )
    (tab_dir / "conformal.md").write_text(table_conformal(conf, alpha), encoding="utf-8")

    fig_discrimination(pooled, fig_dir)
    fig_reliability(runs, fig_dir)
    fig_risk_coverage(runs, fig_dir)
    ad = fig_applicability_domain(runs, fig_dir)
    ad.to_csv(tab_dir / "applicability_domain.csv", index=False)
    ad_lines = [
        "| Model | Spearman ρ(epistemic, NN similarity) | Spearman ρ(NLL, NN similarity) |",
        "|---|---|---|",
    ] + [
        f"| {METHOD_LABEL[r.method]} | {r.spearman_epistemic_vs_sim:+.3f} | "
        f"{r.spearman_nll_vs_sim:+.3f} |"
        for r in ad.itertuples()
    ]
    (tab_dir / "applicability_domain.md").write_text("\n".join(ad_lines), encoding="utf-8")
    fig_conformal(conf, alpha, fig_dir)
    print(f"Tables -> {tab_dir}\nFigures -> {fig_dir}")
    print(table_headline(pooled))


if __name__ == "__main__":
    main()
