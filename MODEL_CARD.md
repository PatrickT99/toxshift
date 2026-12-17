# Model card — Uncertainty-aware Tox21 multitask predictor

## Model details

| | |
|---|---|
| **Developer** | Patrick Tembo (independent portfolio project, 2026) |
| **Model type** | Deep ensemble (5 × multitask MLP, 2048→512→256→12, dropout 0.3) with a last-layer Laplace approximation on member 0 and split-conformal label sets |
| **Input** | SMILES string → 2048-bit ECFP4 (Morgan radius 2) fingerprint |
| **Output** | For each of 12 Tox21 assays: predictive mean P(active), ensemble spread, epistemic uncertainty (mutual information), Laplace predictive mean, conformal label set at α = 0.1 |
| **Training data** | Tox21 (NIH/EPA/FDA Tox21 "Data Challenge 2014" release via DeepChem), 7 823 unique molecules after canonicalisation, scaffold split seed 0: 6 258 train / 782 validation / 783 test |
| **Code / version** | `toxshift` v0.1.0; bundle produced by `scripts/train_final.py` |
| **Licence** | MIT (code); Tox21 data is public domain (US Government work) |

## Intended use

- **Primary use:** research demonstration of how uncertainty quantification (UQ) can be used to
  *triage* in-silico toxicity predictions — i.e. to decide which predictions to trust and which to
  send for experimental follow-up — particularly when the query chemistry differs from the training
  chemistry.
- **Intended users:** computational chemists / data scientists exploring UQ methods; students.
- **Out of scope:** regulatory submissions, clinical or safety decisions, replacement of any
  experimental assay, prediction for inorganic compounds, metals, polymers, mixtures or
  biologics. The model predicts *in-vitro assay activity*, not in-vivo organ toxicity.

## Factors

- **Chemical novelty** is the dominant factor. Performance is reported separately for a *random*
  split (test molecules share scaffolds with training) and a *scaffold* split (zero scaffold
  overlap). The scaffold split is the realistic deployment setting.
- **Assay group.** Nuclear-receptor (NR) assays have fewer actives (2–5 %) than stress-response (SR)
  assays (5–16 %); NR tasks are harder and noisier.
- **Label sparsity.** Each molecule is labelled in a subset of assays (on average 10 of 12); missing
  labels are masked during training, not imputed.

## Metrics

Metrics are averaged over 5 seeds; each seed re-draws the split and re-initialises the networks.
Full tables: [results/tables](results/tables/). Definitions in [README §4](README.md).

| Metric | Why it is reported |
|---|---|
| ROC-AUC, PR-AUC | Ranking quality; PR-AUC is more informative at 2–16 % prevalence |
| NLL, Brier, ECE | Probabilistic quality / calibration of P(active) |
| Risk–coverage curve, AURC, selective NLL at 50–90 % coverage | Does abstaining on the most uncertain predictions reduce error? |
| Error-detection AUROC | Does uncertainty identify the predictions that are wrong? |
| Spearman(uncertainty, 1 − Tanimoto-NN) | Does epistemic uncertainty track chemical novelty? |
| Conformal coverage & set size | Does the α = 0.1 guarantee survive scaffold shift? |

### Headline results (scaffold split, test set, mean over 5 seeds)

<!-- RESULTS:HEADLINE -->
| Model | ROC-AUC | PR-AUC | NLL | ECE | Error-detect AUROC (entropy) | Conformal coverage on actives (Mondrian / standard) |
|---|---|---|---|---|---|---|
| Deep ensemble (this bundle) | 0.758 ± 0.029 | 0.378 ± 0.036 | 0.269 ± 0.030 | 0.022 ± 0.005 | 0.787 ± 0.016 | 0.94 / 0.16 |
| Last-layer Laplace (member 0) | 0.752 ± 0.031 | 0.367 ± 0.042 | 0.274 ± 0.030 | 0.023 ± 0.007 | 0.783 ± 0.018 | 0.94 / 0.16 |
| Logistic regression (reference) | 0.774 ± 0.021 | 0.415 ± 0.037 | 0.252 ± 0.028 | 0.021 ± 0.008 | 0.800 ± 0.011 | 0.93 / 0.17 |

Random-split ROC-AUC for the same models is ≈ 0.81; expect ~0.06 lower on new chemical series.
Per-assay numbers are in `results/metrics_per_task.csv`. Under scaffold shift the ensemble's
per-assay ROC-AUC ranges from 0.70 (NR-ER) to 0.82 (NR-AhR); PR-AUC is lowest for the rarest
endpoints — NR-PPAR-gamma 0.18, SR-ATAD5 0.20, SR-HSE 0.24 — which should be treated as the least
reliable assays.
<!-- /RESULTS:HEADLINE -->

## Training data

- **Source:** `https://deepchem.io.s3-website-us-west-1.amazonaws.com/datasets/tox21.csv.gz`
  (7 831 rows). 8 SMILES fail RDKit parsing and are dropped; duplicates by canonical SMILES are
  merged (label = max).
- **Pre-processing:** canonical SMILES; ECFP4 2048-bit; Bemis–Murcko scaffolds for splitting.
- **Known data issues:** Tox21 HTS labels have assay-level noise (false positives from
  autofluorescence/cytotoxicity, concentration-dependent activity collapsed to binary). Some
  "inactive" labels are "inconclusive" in the raw Tox21 data. No stereochemistry in fingerprints.

## Evaluation data

Held-out test fold of the same dataset under each split protocol. **No external dataset** was
used; results should not be read as generalisation to a different assay platform or chemical
vendor library.

## Ethical considerations & responsible-AI notes

- **Decision support, not decision making.** The model's own outputs include an
  applicability-domain flag and conformal abstention precisely so that humans retain the decision.
  A prediction with both labels in its conformal set, or an "out of domain" flag, should be treated
  as *no prediction*.
- **Asymmetric costs.** A false negative (missed toxicity) is usually far costlier than a false
  positive in safety screening. Default thresholds here are not cost-weighted; users should set
  operating points for their own cost structure.
- **3Rs.** Better-calibrated in-silico screening can reduce animal testing by prioritising
  compounds for experimental assays, but it cannot replace them with this level of evidence.
- **No personal data** is involved.

## Caveats and recommendations

- Fingerprint MLPs plateau early on Tox21 (early-stopping around epoch 5); a random forest on the
  same fingerprints is competitive or better on ROC-AUC. The value of the Bayesian/ensemble
  components lies in the *uncertainty* outputs, not in a discrimination gain.
- Epistemic uncertainty (ensemble disagreement, Laplace variance) is useful for *ranking* compounds
  without biasing the selection toward inactives, but it does **not** rise with fingerprint
  distance from the training set: for very novel inputs the networks produce small activations and
  agree on "inactive". Total predictive entropy is the better detector of *wrong* predictions
  (AUROC ≈ 0.79) but preferentially retains confident negatives.
- Neither the applicability-domain flag nor model uncertainty alone identifies the compounds the
  model will fail on within a scaffold-shifted set; use both, and escalate when either fires.
- Standard split-conformal sets achieve 90 % *marginal* coverage by predicting {inactive}; they
  cover true actives only ~16 % of the time. The bundle uses class-conditional (Mondrian)
  quantiles, which cover actives at ~94 % but return the abstaining set for 60–70 % of
  new-scaffold compounds. Recalibrate on the target chemical series when possible.
- Recommended deployment pattern: (1) check applicability-domain flag → (2) inspect conformal set
  → (3) only then read P(active); escalate to experiment when (1) or (2) fail.

## Reproducibility

```bash
uv sync --extra app
uv run python scripts/prepare_data.py
uv run python scripts/run_benchmark.py          # ~1 h CPU, 5 seeds × 2 splits
uv run python scripts/make_figures.py
uv run python scripts/train_final.py             # builds models/final/bundle.pt
uv run streamlit run app/app.py
```
