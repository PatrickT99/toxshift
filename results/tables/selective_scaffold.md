Split: **scaffold**. Ranking score: entropy = total predictive entropy; epistemic = mutual information (sampling methods only).

| Model | Score | AURC (NLL) ↓ | E-AURC ↓ | Error-detect AUROC ↑ | ROC-AUC @100 % | @80 % | @50 % |
|---|---|---|---|---|---|---|---|
| Logistic regression | entropy | 0.133 ± 0.027 | 0.102 ± 0.024 | 0.800 ± 0.011 | 0.829 | 0.705 | 0.611 |
| Random forest | entropy | 0.182 ± 0.042 | 0.149 ± 0.038 | 0.789 ± 0.012 | 0.816 | 0.680 | 0.589 |
| Random forest | epistemic | 0.182 ± 0.042 | 0.149 ± 0.038 | 0.789 ± 0.012 | 0.816 | 0.678 | 0.586 |
| MLP | entropy | 0.174 ± 0.042 | 0.146 ± 0.039 | 0.784 ± 0.019 | 0.801 | 0.679 | 0.573 |
| MLP + temperature | entropy | 0.160 ± 0.035 | 0.122 ± 0.033 | 0.787 ± 0.015 | 0.804 | 0.684 | 0.586 |
| MC dropout | entropy | 0.170 ± 0.040 | 0.140 ± 0.038 | 0.785 ± 0.019 | 0.802 | 0.679 | 0.572 |
| MC dropout | epistemic | 0.183 ± 0.044 | 0.153 ± 0.042 | 0.706 ± 0.048 | 0.802 | 0.767 | 0.719 |
| Last-layer Laplace | entropy | 0.173 ± 0.041 | 0.144 ± 0.039 | 0.783 ± 0.018 | 0.801 | 0.680 | 0.574 |
| Last-layer Laplace | epistemic | 0.180 ± 0.045 | 0.151 ± 0.042 | 0.743 ± 0.020 | 0.801 | 0.734 | 0.627 |
| Deep ensemble | entropy | 0.167 ± 0.042 | 0.137 ± 0.040 | 0.787 ± 0.016 | 0.808 | 0.678 | 0.583 |
| Deep ensemble | epistemic | 0.195 ± 0.049 | 0.165 ± 0.046 | 0.683 ± 0.035 | 0.808 | 0.768 | 0.739 |