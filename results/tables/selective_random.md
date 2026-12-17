Split: **random**. Ranking score: entropy = total predictive entropy; epistemic = mutual information (sampling methods only).

| Model | Score | AURC (NLL) ↓ | E-AURC ↓ | Error-detect AUROC ↑ | ROC-AUC @100 % | @80 % | @50 % |
|---|---|---|---|---|---|---|---|
| Logistic regression | entropy | 0.085 ± 0.012 | 0.062 ± 0.012 | 0.819 ± 0.016 | 0.853 | 0.718 | 0.627 |
| Random forest | entropy | 0.106 ± 0.026 | 0.090 ± 0.026 | 0.831 ± 0.019 | 0.863 | 0.741 | 0.656 |
| Random forest | epistemic | 0.106 ± 0.026 | 0.090 ± 0.026 | 0.830 ± 0.019 | 0.863 | 0.742 | 0.658 |
| MLP | entropy | 0.102 ± 0.015 | 0.086 ± 0.015 | 0.814 ± 0.011 | 0.846 | 0.704 | 0.599 |
| MLP + temperature | entropy | 0.097 ± 0.008 | 0.076 ± 0.008 | 0.814 ± 0.009 | 0.846 | 0.705 | 0.593 |
| MC dropout | entropy | 0.100 ± 0.015 | 0.082 ± 0.015 | 0.814 ± 0.010 | 0.847 | 0.703 | 0.604 |
| MC dropout | epistemic | 0.103 ± 0.015 | 0.085 ± 0.015 | 0.772 ± 0.015 | 0.847 | 0.759 | 0.687 |
| Last-layer Laplace | entropy | 0.102 ± 0.015 | 0.085 ± 0.015 | 0.813 ± 0.011 | 0.846 | 0.702 | 0.599 |
| Last-layer Laplace | epistemic | 0.107 ± 0.014 | 0.091 ± 0.014 | 0.784 ± 0.009 | 0.846 | 0.734 | 0.617 |
| Deep ensemble | entropy | 0.095 ± 0.011 | 0.077 ± 0.011 | 0.817 ± 0.009 | 0.851 | 0.706 | 0.600 |
| Deep ensemble | epistemic | 0.107 ± 0.010 | 0.089 ± 0.010 | 0.752 ± 0.012 | 0.851 | 0.785 | 0.719 |