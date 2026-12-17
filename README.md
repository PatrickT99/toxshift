# Uncertainty-Aware Molecular Toxicity Prediction Under Chemical Distribution Shift

**Does knowing when a toxicity model is unsure make it safer to use on new chemistry?**
A controlled benchmark of deep ensemble models, Monte Carlo dropout, and a last-layer Laplace
approximation on the Tox21 assays, evaluated under scaffold shift with calibration,
selective prediction, applicability-domain and conformal analyses to address this.

![Python](https://img.shields.io/badge/python-3.11-blue) ![License](https://img.shields.io/badge/license-MIT-blue) [![Model card](https://img.shields.io/badge/model_card-read-blue)](MODEL_CARD.md) [![Streamlit demo](https://img.shields.io/badge/demo-Streamlit-red)](#7-interactive-demo)

---

## 1. Motivation

In early drug discovery, computational toxicity models are used to triage which compounds
go forward to expensive, slow and often animal-based safety assays. A model that is accurate
on average but wrong on unfamiliar chemistry is dangerous in such a setting. The
molecules a project team most wants predictions for are the novel ones.

A toxicity model is therefore only useful if it can **tell the chemist when not to trust it**.
This project asks whether uncertainty quantification (UQ) techniques deliver and measure this
property in practice.

The work is framed around the following questions:

| Decision-maker question | Statistical property measured here |
|---|---|
| "How accurate is the model on my chemistry, not the benchmark?" | Discrimination under scaffold shift vs random split |
| "When it says 30 % probability of toxicity, is it 30 %?" | Calibration (ECE, reliability diagrams, Brier, NLL) |
| "Which predictions should I send to the lab instead of trusting?" | Selective prediction / risk–coverage, error-detection AUROC |
| "Is this compound inside the model's applicability domain?" | Epistemic uncertainty vs Tanimoto distance to training set |
| "Can I attach a guarantee to the prediction?" | Split-conformal coverage, and how it fails under shift |

## 2. Research question and hypotheses

**RQ.** Can uncertainty quantification improve the *reliability* of molecular toxicity
prediction when models are applied to structurally novel compounds?

Falsifiable hypotheses tested in this repo:

- **H1 (Shift hurts):** Scaffold splitting degrades both discrimination (ROC-AUC) and calibration (ECE) 
  relative to random splitting across every model.
- **H2 (UQ calibrates):** Deep ensembles, MC-dropout and last-layer Laplace are better calibrated
  than a deterministic MLP of identical architecture, and the gap widens under scaffold shift.
- **H3 (Uncertainty tracks novelty):** Epistemic uncertainty rises with Tanimoto distance to
  the nearest training compound and is a stronger predictor of errors than aleatoric uncertainty under scaffold shift.
- **H4 (Abstention pays):** Rejecting the most uncertain 10–20% of test compounds recovers a
  substantial fraction of the performance lost to scaffold shift.
- **H5 (Guarantees are conditional):** Split-conformal prediction hits its target coverage rate
  under random splitting, but falls short under scaffold splitting, showing how much reliability is
  lost when test molecules differ from training molecules.


## 3. Data

**Tox21** (Tox21 Data Challenge 2014, via the MoleculeNet/DeepChem mirror) comprises 7,831 compounds
screened against **12 assays**: 7 nuclear-receptor (NR) panels and 5 stress-response (SR) panels.
Because labels are **sparse** (~17% missing per task) and **imbalanced** (2–12% active), each task
is treated as a masked binary classification problem and PR-AUC is reported alongside ROC-AUC.

| Group | Assays |
| --- | --- |
| Nuclear receptor (NR) | AR, AR-LBD, AhR, Aromatase, ER, ER-LBD, PPAR-γ |
| Stress response (SR) | ARE, ATAD5, HSE, MMP, p53 |

## 4. Experimental design

```
SMILES ──► RDKit canonicalisation ──► Morgan fingerprint (ECFP4, 2048 bits)
                 │
                 ├──► random split 80/10/10        (in-distribution)
                 └──► Bemis–Murcko scaffold split  (distribution shift)
                                   │
                                   ▼
          ┌───────────────┬────────────────┬──────────────────┬──────────────────┐
          │  Logistic reg │  Random forest │  Multitask MLP   │  MLP + UQ heads  │
          │  (per task)   │  (per task)    │  (deterministic) │  MC-dropout      │
          │               │  vote variance │                  │  deep ensemble   │
          │               │                │                  │  LL-Laplace      │
          └───────────────┴────────────────┴──────────────────┴──────────────────┘
                                   │
                                   ▼
   discrimination · calibration · risk–coverage · applicability domain · conformal
```

Molecules were canonicalised with RDKit and featurised as 2,048-bit binary Morgan fingerprints of radius 2 (equivalent to ECFP4).

### Models

| Model | Uncertainty source | Role |
| --- | --- | --- |
| Logistic regression (one per assay) | Predicted probability only | Classical baseline |
| Random forest (one per assay) | Variance of tree votes | Strong tabular baseline with "free" UQ |
| Multitask MLP | Predicted probability only | Deterministic deep baseline |
| MC-dropout MLP | $T$ stochastic forward passes | Approximate Bayesian (Gal & Ghahramani, 2016) |
| Deep ensemble ($M=5$) | Disagreement across independently trained members | Approximate Bayesian / non-parametric ensemble (Lakshminarayanan et al., 2017) |
| Last-layer Laplace MLP | Gaussian posterior over final-layer weights (`laplace-torch`) | Post-hoc Bayesian approximation; same training cost as one MLP |

All neural models share an identical architecture and training recipe. Only the uncertainty mechanism varies, ensuring that performance differences are attributable to the UQ method rather than model capacity.

### Evaluation

- **Discrimination:** ROC-AUC and PR-AUC per assay, reported as mean ± s.d. over 5 seeds.
- **Probabilistic quality:** Negative log-likelihood (NLL), Brier score, expected calibration error (ECE) and reliability diagrams.
- **Uncertainty utility:** Risk–coverage curves and area under the risk–coverage curve (AURC); AUROC of the uncertainty score for detecting misclassifications; decomposition of predictive entropy into **aleatoric** (expected entropy) and **epistemic** (mutual information) components.
- **Distribution shift:** All metrics reported for both random and scaffold splits; uncertainty plotted against nearest-neighbour Tanimoto distance to the training set.
- **Conformal prediction:** Mondrian (per-assay) split-conformal prediction sets; empirical coverage and average set size evaluated under both splits.


## 5. Results

> All numbers: mean ± s.d. over 5 seeds, test fold, pooled over 12 assays unless stated.
> Regenerated by `scripts/make_figures.py` from `results/`; full tables in
> [results/tables](results/tables/), figures in [results/figures](results/figures/).


| | Hypothesis | Verdict |
|---|---|---|
| H1 | Scaffold shift degrades every model |  **Supported:** Mean ROC-AUC decreased by 0.040–0.072 across all models; mean NLL increased by 0.065–0.079, and ECE increased by 0.006–0.011 (about 1.5–2.3×) |
| H2 | UQ methods are better calibrated than a plain MLP, especially under shift | **Weakly supported:** On the scaffold split, temperature scaling improves MLP NLL and ECE; the ensemble, MC dropout and Laplace provide only small or inconsistent calibration gains over the plain MLP |
| H3 | Epistemic uncertainty rises with chemical novelty (Tanimoto distance) | **Not supported:** Neural epistemic uncertainty does not consistently track Tanimoto novelty, and is only weakly related to predictive error in the scaffold-split set. |
| H4 | Abstention on uncertain predictions reduces error |  **Supported (with qualification):** uncertainty ranking improves selective prediction, but performance depends on the score; epistemic uncertainty better preserves ROC-AUC at 50% coverage, while predictive entropy gives stronger error-detection AUROC |
| H5 | Conformal coverage breaks under scaffold shift | **Not supported for marginal coverage:** Standard conformal sets maintain approximately 90% coverage under shift (0.896 vs 0.905 random), but achieve this largely through predicting inactive labels. Active-label coverage remains around 16–17%. |

### 5.1 Headline: does uncertainty help under scaffold shift? (H1)

| Model | Split | ROC-AUC ↑ | PR-AUC ↑ | NLL ↓ | ECE ↓ |
|---|---|---|---|---|---|
| Logistic regression | random | 0.813 ± 0.013 | 0.448 ± 0.033 | 0.187 ± 0.009 | 0.009 ± 0.004 |
| Logistic regression | scaffold | 0.774 ± 0.021 | 0.415 ± 0.037 | 0.252 ± 0.028 | 0.021 ± 0.008 |
| Random forest | random | 0.831 ± 0.012 | 0.468 ± 0.024 | 0.193 ± 0.013 | 0.012 ± 0.001 |
| Random forest | scaffold | 0.760 ± 0.029 | 0.417 ± 0.038 | 0.266 ± 0.028 | 0.018 ± 0.008 |
| MLP | random | 0.810 ± 0.016 | 0.427 ± 0.032 | 0.196 ± 0.011 | 0.014 ± 0.003 |
| MLP | scaffold | 0.752 ± 0.031 | 0.367 ± 0.041 | 0.275 ± 0.030 | 0.023 ± 0.006 |
| MLP + temperature | scaffold | 0.752 ± 0.031 | 0.367 ± 0.041 | 0.270 ± 0.026 | 0.020 ± 0.006 |
| MC dropout | scaffold | 0.752 ± 0.031 | 0.367 ± 0.042 | 0.273 ± 0.030 | 0.021 ± 0.007 |
| Last-layer Laplace | scaffold | 0.752 ± 0.031 | 0.367 ± 0.042 | 0.274 ± 0.030 | 0.023 ± 0.007 |
| Deep ensemble | random | 0.814 ± 0.012 | 0.436 ± 0.024 | 0.191 ± 0.008 | 0.012 ± 0.002 |
| Deep ensemble | scaffold | 0.758 ± 0.029 | 0.378 ± 0.036 | 0.269 ± 0.030 | 0.022 ± 0.005 |

![Fig 1](results/figures/fig1_discrimination.png)

- Every model loses 0.04–0.07 ROC-AUC and gains ~0.07 NLL when test scaffolds are unseen
  ([shift_delta.md](results/tables/shift_delta.md)). The seed-to-seed spread also roughly doubles. Which scaffolds land in the test fold matters as much as the model.
- **The simplest model generalises best.** Logistic regression on ECFP4 degrades least (−0.040)
  and is the best scaffold-split model on ROC-AUC and NLL. Random forest is the best in-distribution
  model but degrades most (−0.072). This is consistent with the Tox21 Challenge era finding that
  fingerprint-based models are hard to beat and that deep nets' advantage on Tox21 is modest.
- The deep ensemble improves on its own member 0 by only +0.006 ROC-AUC / −0.006 NLL under shift.
  MC dropout and Laplace are indistinguishable from the single MLP on these pooled metrics — the
  **predictive mean** is barely changed by any of the UQ methods. Their value, if any, must come
  from the uncertainty itself (§5.3–5.5).

### 5.2 Calibration (H2)

![Fig 2](results/figures/fig2_reliability.png)

- In distribution, all models are well calibrated (ECE 0.009–0.015). Under scaffold shift ECE
  roughly doubles (0.018–0.023) and the reliability curves bow *above* the diagonal in the 0.2–0.5
  range: models become **under-confident on actives** — a compound predicted at 30 % is active
  ~40 % of the time. This is the opposite of the over-confidence usually reported for neural nets
  and reflects the low-prevalence prior pulling predictions toward "inactive".
- Per-task temperature scaling fitted on the (scaffold-split) validation fold gives the best NLL
  and ECE among the neural methods under shift (0.270 / 0.020). Ensembles and Laplace do not
  improve calibration over the single MLP here; their predictive distributions are too close to
  the MAP network (see H3).

### 5.3 Selective prediction (H4)

![Fig 3](results/figures/fig3_risk_coverage.png)

Scaffold split; "entropy" = total predictive entropy, "epistemic" = mutual information
(sampling methods only). Full table: [selective_scaffold.md](results/tables/selective_scaffold.md).

| Model | Ranked by | AURC (NLL) ↓ | Error-detect AUROC ↑ | Retained ROC-AUC @80 % | @50 % |
|---|---|---|---|---|---|
| Logistic regression | entropy | **0.133 ± 0.027** | **0.800 ± 0.011** | 0.705 | 0.611 |
| MLP + temperature | entropy | 0.160 ± 0.035 | 0.787 ± 0.015 | 0.684 | 0.586 |
| Deep ensemble | entropy | 0.167 ± 0.042 | 0.787 ± 0.016 | 0.678 | 0.583 |
| Deep ensemble | epistemic | 0.195 ± 0.049 | 0.683 ± 0.035 | **0.768** | **0.739** |
| MC dropout | epistemic | 0.183 ± 0.044 | 0.706 ± 0.048 | 0.767 | 0.719 |
| Last-layer Laplace | epistemic | 0.180 ± 0.045 | 0.743 ± 0.020 | 0.734 | 0.627 |

- **Abstention works.** Keeping the 30 % of predictions with lowest entropy cuts mean NLL from
  0.25 → 0.08 (logistic regression) and 0.27 → 0.15 (ensemble). Entropy detects misclassifications
  with AUROC ≈ 0.78–0.80 for every model — including the point-estimate ones.
- **But the two uncertainty types answer different questions.** Ranking by total entropy keeps
  confident *negatives* (the bulk of a 2–16 %-prevalence dataset) and discards positives, so the
  retained set's ROC-AUC collapses to ≈ 0.58 at 50 % coverage even though its error is low.
  Ranking by epistemic uncertainty (model disagreement) does not have this confound: the retained
  set's ROC-AUC stays at 0.72–0.77 for the ensemble and MC dropout, at the cost of a worse
  risk–coverage curve. In practice: *use entropy to flag predictions likely to be wrong; use
  epistemic uncertainty to choose which compounds to test without biasing the selection toward
  "inactive"*.
- The ensemble's epistemic signal is tiny in absolute terms (mean MI ≈ 0.002 nats) yet still ranks
  informatively — a reminder that uncertainty *magnitudes* from these methods are not comparable
  across methods, only their *orderings*.

### 5.4 Applicability domain (H3)

![Fig 4](results/figures/fig4_applicability_domain.png)

| Model | Spearman ρ(epistemic, NN similarity) | Spearman ρ(NLL, NN similarity) |
|---|---|---|
| Random forest | −0.109 | −0.106 |
| MC dropout | +0.039 | +0.024 |
| Last-layer Laplace | +0.114 | +0.024 |
| Deep ensemble | +0.018 | +0.020 |

The expected signature — uncertainty and error both rising as the query molecule gets further from
the training set — **does not appear** for the neural methods:

- Their epistemic uncertainty is flat-to-*increasing* with nearest-neighbour similarity (ρ > 0,
  panel b). For novel fingerprints the networks are *confidently* uncertain-free: a sparse,
  unfamiliar bit pattern produces small activations, a logit near the (negative) bias, and a
  near-zero variance across ensemble members or posterior samples. This is the well-known failure
  mode in which ReLU networks extrapolate with high confidence. Only the random forest shows the
  expected (weak) negative trend, because tree votes genuinely fragment on unfamiliar inputs.
- Error itself is nearly flat in NN similarity across the 0.2–0.8 range (panel c, ρ ≈ 0.02); only
  near-duplicates (similarity > 0.9) are clearly easier. Within a scaffold-split test set *all*
  molecules are moderately novel, and a single Tanimoto nearest-neighbour distance is too coarse a
  measure of "novelty that matters" for a 12-assay panel.
- **Implication for deployment:** a fingerprint-similarity applicability-domain flag and the
  model's own epistemic uncertainty are *complementary*, not redundant — neither alone identifies
  the compounds the model will get wrong. The demo app therefore shows both. A stronger test of
  H3 needs a genuinely out-of-distribution query set (e.g. ToxCast compounds absent from Tox21)
  rather than the diffuse shift inside a scaffold split.

### 5.5 Conformal coverage (H5)

![Fig 5](results/figures/fig5_conformal.png)

Nominal coverage 1 − α = 0.90; full table: [conformal.md](results/tables/conformal.md).

| Model | Split | Mondrian | Coverage | Coverage (actives) | Avg set size |
|---|---|---|---|---|---|
| Deep ensemble | random | no | 0.906 ± 0.005 | 0.162 ± 0.006 | 0.97 |
| Deep ensemble | scaffold | no | 0.895 ± 0.022 | 0.160 ± 0.019 | 1.02 |
| Deep ensemble | random | yes | 0.909 ± 0.005 | 0.938 ± 0.011 | 1.60 |
| Deep ensemble | scaffold | yes | 0.904 ± 0.025 | 0.939 ± 0.018 | 1.68 |

- **The marginal guarantee survives scaffold shift** — coverage drops only from 0.906 to 0.895,
  within seed-to-seed variation, for every model. H5 as stated is not supported.
- **But marginal coverage is vacuous at 2–16 % prevalence.** Standard split-conformal sets are
  almost always {inactive} (average size ≈ 1.0) and cover true actives only ~16 % of the time.
  The 90 % promise is kept entirely on the easy class.
- **Mondrian (per-class) calibration** restores active coverage to ≈ 0.94 under both splits — but
  at the price of average set size 1.6–1.7, i.e. **60–70 % of scaffold-novel compounds receive the
  abstaining set {active, inactive}**. That is the honest statement of what these models know: at
  a 10 % error budget they can confidently classify about a third of new-scaffold compounds.

### 5.6 What this means for a toxicology team

1. Report scaffold-split numbers; random-split numbers overstate ROC-AUC by ~0.06 on Tox21.
2. Prefer a well-regularised simple model plus temperature scaling as the probability backbone;
   add an ensemble for its *ranking* uncertainty, not for accuracy.
3. Triage with two signals: entropy for "is this prediction likely wrong", epistemic disagreement
   for "which compounds to test next".
4. Use class-conditional conformal sets; treat a two-label set as "no call".
5. Do not trust a fingerprint-similarity domain flag *or* model uncertainty alone to detect the
   compounds the model will fail on.

## 6. Deliverables

| Artefact | Location |
|---|---|
| Reproducible benchmark code | `src/toxshift/`, `scripts/` |
| Exploratory analysis | `notebooks/` |
| Technical report | Planned in `reports/` |
| Model card (intended use, limitations, failure modes) | `MODEL_CARD.md` |
| Interactive demo — paste a SMILES, get per-assay risk with uncertainty and an applicability-domain flag | `app/` |

## 7. Interactive demo

The Streamlit app provides per-assay toxicity predictions, uncertainty estimates, conformal label sets, and an applicability-domain check.

```powershell
uv sync --extra app
uv run python scripts/train_final.py
uv run streamlit run app/app.py
```

The demo runs locally at `http://localhost:8501` and requires the final model bundle in `models/final/bundle.pt`.

## 8. Reproducibility

```powershell
uv sync --extra app                       # create environment from uv.lock (streamlit extra for the demo)
uv run python scripts/prepare_data.py     # download Tox21, featurise, build splits  -> data/processed/
uv run python scripts/run_benchmark.py    # train + evaluate all models, all splits, all seeds -> results/  (~1 h CPU)
uv run python scripts/make_figures.py     # regenerate figures and README tables
uv run python scripts/train_final.py      # train the demo bundle -> models/final/bundle.pt
uv run pytest                             # unit tests
uv run streamlit run app/app.py           # demo
```

`scripts/run_benchmark.py --quick` runs a single seed with a 50-tree forest and 2 ensemble members
for a ~2-minute end-to-end smoke test.

All randomness (split, initialisation, dropout, ensemble members) is controlled by explicit
seeds recorded alongside every result file.

## 9. Repository layout

```
.
├── src/toxshift/
│   ├── data.py          # download, clean, canonicalise Tox21
│   ├── features.py      # Morgan fingerprints, Tanimoto utilities
│   ├── splits.py        # random and Bemis–Murcko scaffold splits
│   ├── models/          # baselines, multitask MLP, MC dropout, ensemble, Laplace
│   ├── uncertainty.py   # entropy decomposition, conformal prediction
│   └── evaluation.py    # discrimination, calibration, risk–coverage metrics
├── scripts/             # prepare_data, run_benchmark, make_figures, train_final
├── configs/default.yaml # every hyper-parameter used by the benchmark
├── notebooks/           # exploratory_analysis.ipynb — EDA that motivates the design
├── tests/               # unit tests for splits, metrics, conformal (pytest)
├── app/                 # Streamlit demo (needs models/final/bundle.pt from train_final.py)
├── reports/             # technical report source (Pandoc Markdown + BibTeX) + PDF
└── results/             # metrics (csv), tables (md) and figures, regenerated by scripts
```

## 10. Glossary

- **Scaffold split** — compounds are grouped by their Bemis–Murcko core (ring system + linkers)
  so that test molecules have scaffolds never seen in training. A proxy for "new chemical series".
- **Calibration** — agreement between predicted probabilities and observed frequencies.
- **Aleatoric vs epistemic uncertainty** — noise inherent in the assay label vs uncertainty from
  the model having seen too little similar data. Only the latter shrinks with more data, and only
  the latter should flag novel chemistry.
- **Selective prediction** — letting the model abstain on its least confident inputs; the
  risk–coverage curve shows the error rate as a function of how many predictions are kept.
- **Applicability domain** — the region of chemical space in which a model's predictions are
  considered reliable; here estimated from Tanimoto similarity to the training set.
- **Conformal prediction** — a distribution-free wrapper that turns any scorer into prediction
  sets with a guaranteed coverage rate — provided calibration and test data are exchangeable.
- **Laplace approximation** — a Gaussian approximation to the Bayesian posterior over network
  weights centred at the trained solution; applied to the last layer only it is cheap and post-hoc.

## References

- Huang R. et al. (2016). Tox21 Challenge to build predictive models of nuclear receptor and
  stress response pathways. *Front. Environ. Sci.*
- Wu Z. et al. (2018). MoleculeNet: a benchmark for molecular machine learning. *Chem. Sci.*
- Gal Y., Ghahramani Z. (2016). Dropout as a Bayesian approximation. *ICML*.
- Lakshminarayanan B. et al. (2017). Simple and scalable predictive uncertainty estimation using
  deep ensembles. *NeurIPS*.
- Daxberger E. et al. (2021). Laplace Redux — effortless Bayesian deep learning. *NeurIPS*.
- Angelopoulos A., Bates S. (2023). Conformal prediction: a gentle introduction. *Found. Trends ML*.
- Hirschfeld L. et al. (2020). Uncertainty quantification using neural networks for molecular
  property prediction. *J. Chem. Inf. Model.*

