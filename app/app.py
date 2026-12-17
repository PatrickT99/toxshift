"""Streamlit demo: per-assay toxicity risk with uncertainty and an applicability-domain flag.

Run with:  uv run streamlit run app/app.py
Requires:  uv run python scripts/train_final.py   (creates models/final/bundle.pt)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from rdkit import Chem
from rdkit.Chem import Draw
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxshift.config import TASK_GROUP
from toxshift.features import (
    morgan_fingerprints,
    murcko_scaffold,
    tanimoto_matrix,
)
from toxshift.models.laplace import LastLayerLaplace
from toxshift.models.mlp import (
    MultitaskMLP,
    extract_features,
    predict_logits,
)
from toxshift.uncertainty import decompose

BUNDLE_PATH = ROOT / "models" / "final" / "bundle.pt"

ASSAY_DESCRIPTION = {
    "NR-AR": "Androgen receptor agonism",
    "NR-AR-LBD": "Androgen receptor ligand-binding domain",
    "NR-AhR": "Aryl hydrocarbon receptor activation",
    "NR-Aromatase": "Aromatase inhibition",
    "NR-ER": "Oestrogen receptor agonism",
    "NR-ER-LBD": "Oestrogen receptor ligand-binding domain",
    "NR-PPAR-gamma": "PPAR-γ agonism",
    "SR-ARE": "Antioxidant response element (oxidative stress)",
    "SR-ATAD5": "ATAD5 genotoxic stress",
    "SR-HSE": "Heat-shock response",
    "SR-MMP": "Mitochondrial membrane potential disruption",
    "SR-p53": "p53 DNA-damage pathway activation",
}


@st.cache_resource(show_spinner="Loading model bundle…")
def load_bundle():
    bundle = torch.load(BUNDLE_PATH, weights_only=False)
    cfg = bundle["mlp_config"]
    members = []
    for sd in bundle["members"]:
        m = MultitaskMLP(
            bundle["in_dim"], len(bundle["tasks"]), tuple(cfg["hidden"]), cfg["dropout"]
        )
        m.load_state_dict(sd)
        m.eval()
        members.append(m)
    la = LastLayerLaplace()
    la.W_, la.L_, la.lambda_ = (
        bundle["laplace"]["W"],
        bundle["laplace"]["L"],
        bundle["laplace"]["lambda"],
    )
    X_train = np.unpackbits(bundle["train_fingerprints"], axis=1)[:, : bundle["in_dim"]]
    return bundle, members, la, X_train


def predict(smiles: str, bundle, members, la, X_train, n_laplace: int = 200):
    x = morgan_fingerprints([smiles])
    logits = np.concatenate([predict_logits(m, x) for m in members], axis=0)  # (M, 1, K)
    ens = decompose(expit(logits))
    lap = decompose(
        la.predict_samples(extract_features(members[0], x), n_samples=n_laplace, seed=0)
    )

    sim = tanimoto_matrix(x, X_train)[0]
    nn_idx = np.argsort(sim)[::-1][:3]
    tasks = bundle["tasks"]
    q = bundle["conformal_quantiles"]  # (K, 2): per-class Mondrian quantiles
    p = ens["mean"][0]
    sets = []
    for k in range(len(tasks)):
        inactive_ok = p[k] <= q[k, 0]
        active_ok = 1 - p[k] <= q[k, 1]
        if inactive_ok and active_ok:
            sets.append("{active, inactive} — abstain")
        elif active_ok:
            sets.append("{active} — inactive rejected")
        elif inactive_ok:
            sets.append("{inactive} — active rejected")
        else:
            sets.append("∅ — neither label conforms")

    df = pd.DataFrame(
        {
            "Assay": tasks,
            "Group": [TASK_GROUP[t] for t in tasks],
            "Description": [ASSAY_DESCRIPTION[t] for t in tasks],
            "P(active)": p,
            "Ensemble spread (±)": ens["std"][0],
            "Epistemic (MI, nats)": ens["epistemic"][0],
            "Laplace P(active)": lap["mean"][0],
            f"Conformal set (α={bundle['conformal_alpha']})": sets,
        }
    )
    return df, sim, nn_idx


def domain_verdict(nn_sim: float, ref: np.ndarray) -> tuple[str, str]:
    pct = float((ref < nn_sim).mean() * 100)
    base = f"Nearest training neighbour similarity {nn_sim:.2f}"
    if nn_sim >= np.quantile(ref, 0.25):
        return "In domain", f"{base} (higher than {pct:.0f}% of validation compounds)."
    if nn_sim >= np.quantile(ref, 0.05):
        return (
            "Edge of domain",
            f"{base} (lower than {100 - pct:.0f}% of validation compounds) — treat with caution.",
        )
    return (
        "Out of domain",
        f"{base} (lower than {100 - pct:.0f}% of validation compounds) — predictions unreliable.",
    )


def main() -> None:
    st.set_page_config(page_title="Uncertainty-aware Tox21 predictor", layout="wide")
    st.title("Uncertainty-aware molecular toxicity prediction")
    st.caption(
        "Deep ensemble + last-layer Laplace trained on Tox21 (scaffold split). "
        "Research demo — not for regulatory or clinical decision-making. See MODEL_CARD.md."
    )

    if not BUNDLE_PATH.exists():
        st.error(
            f"Model bundle not found at {BUNDLE_PATH}. "
            "Run `uv run python scripts/train_final.py` first."
        )
        return
    bundle, members, la, X_train = load_bundle()

    examples = {
        "Bisphenol A (known ER active)": "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1",
        "Caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "Flutamide (AR antagonist)": "CC(C)C(=O)Nc1ccc([N+](=O)[O-])c(C(F)(F)F)c1",
        "Novel-looking spiro compound": "O=C1NC2(CCOCC2)C(=O)N1c1ccc(Cl)cc1F",
    }
    col_in, col_mol = st.columns([2, 1])
    with col_in:
        choice = st.selectbox("Example molecules", list(examples) + ["(custom)"])
        default = examples.get(choice, "")
        smiles = st.text_input("SMILES", value=default, placeholder="Paste a SMILES string").strip()
    if not smiles:
        st.info("Enter a SMILES string to get predictions.")
        return
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        st.error("RDKit could not parse that SMILES.")
        st.stop()
    with col_mol:
        st.image(
            Draw.MolToImage(mol, size=(300, 220)),
            caption=f"Scaffold: {murcko_scaffold(smiles) or '(acyclic)'}",
        )

    df, sim, nn_idx = predict(smiles, bundle, members, la, X_train)

    verdict, detail = domain_verdict(float(sim[nn_idx[0]]), bundle["valid_nn_similarity"])
    colour = {"In domain": "success", "Edge of domain": "warning", "Out of domain": "error"}[
        verdict
    ]
    getattr(st, colour)(f"**Applicability domain: {verdict}.** {detail}")

    st.subheader("Per-assay predictions")
    styled = df.style.format(
        {
            "P(active)": "{:.2f}",
            "Ensemble spread (±)": "{:.3f}",
            "Epistemic (MI, nats)": "{:.3f}",
            "Laplace P(active)": "{:.2f}",
        }
    ).background_gradient(subset=["P(active)"], cmap="Reds", vmin=0, vmax=1)
    st.dataframe(styled, use_container_width=True, hide_index=True)

    with st.expander("Nearest training compounds"):
        cols = st.columns(3)
        for c, i in zip(cols, nn_idx, strict=True):
            s = str(bundle["train_smiles"][i])
            c.image(Draw.MolToImage(Chem.MolFromSmiles(s), size=(250, 180)))
            c.caption(f"Tanimoto {sim[i]:.2f}\n`{s}`")

    with st.expander("Explanation"):
        st.markdown(
            """
- **P(active)** — ensemble mean probability that the compound is active in the assay.
- **Ensemble spread / Epistemic** — disagreement between the five ensemble members. High
  values mean the model has seen little similar chemistry; verify experimentally.
- **Laplace P(active)** — predictive mean from a last-layer Laplace posterior on member 0; a
  second, independently derived uncertainty-aware estimate.
- **Conformal set** — labels that cannot be rejected at the configured error rate, calibrated
  per class (Mondrian) on held-out scaffolds so that actives are covered as reliably as
  inactives. Read it as a *statistical test*, not a probability: "inactive rejected" means the
  compound looks more active than 90 % of known inactives in that assay, even if P(active) is
  well below 0.5. A set with both labels means the model abstains — this happens for roughly
  two thirds of new-scaffold compounds.
- **Applicability domain** — Tanimoto similarity to the closest training molecule, compared with
  the distribution for validation compounds. Out-of-domain compounds get unreliable predictions
  regardless of how confident the probabilities look.
            """
        )


if __name__ == "__main__":
    from streamlit.runtime import exists as _streamlit_running

    if _streamlit_running():
        main()
    else:
        sys.exit("This is a Streamlit app. Launch it with:  uv run streamlit run app/app.py")
