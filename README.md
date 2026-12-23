# Employee Attrition & HR Analytics 2026: Kaggle Competition

Predicting which employees will leave a company, on a large synthetic HR dataset. The metric is
**ROC AUC**. This repository documents the full workflow: EDA, gradient boosting, neural networks,
generative classifiers, blending, and diagnostics. Code was written in Kaggle notebooks; this repo
archives the method, the experiments, and the reusable modules.

- Dataset page: https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026/data
- Task: binary classification of `attrition`
- Train: 699,689 rows x 28 columns (27 features + target) | Test: 299,867 rows | No missing values
- Attrition rate: about 17.8 %

## Results at a glance

| Approach | OOF ROC AUC (5-fold) |
|---|---|
| LightGBM baseline | 0.8351 |
| LightGBM + feature engineering | 0.8354 |
| Best single model (LightGBM, depth 3, Optuna) | **0.8360** |
| Best neural network (FT-Transformer) | 0.8337 |
| **Blend of 5 tree models (non-negative logit weights)** | **0.8362** (cross-validated) |

Target was 0.84. Sixteen models from several families converge to roughly 0.836, which points to a
**noise ceiling** in the labels rather than a modelling gap. See [insights.md](insights.md).

![Single-model OOF AUC](assets/model_auc.png)

## Approach

1. **EDA**: univariate AUC, target rate by decile and by category, correlation structure.
2. **Validation**: stratified 5-fold with fixed seed, identical for every model so out-of-fold (OOF)
   predictions can be blended. Adversarial validation shows no train/test shift (AUC 0.5013).
3. **Gradient boosting**: LightGBM, XGBoost (depth 1 to 6), CatBoost; Optuna tuning with one study per
   depth.
4. **Models of a different nature**: TabM, RealMLP, ResNet, FT-Transformer (pytabkit), a denoising
   auto-encoder + DNN (TensorFlow), generative classifiers (QDA, per-class Gaussian mixture).
5. **Blending**: non-negative weights fitted on logits of the OOF predictions, scored with an honest
   cross-validated estimate.
6. **Diagnostics**: dataset-original comparison and generator-artifact checks (count encoding, value
   clipping, duplicates, row-order leakage).

## Key findings

- The signal comes from **well-being variables**: `engagement_score`, `burnout_score`,
  `manager_support_score`, then overtime and work-life balance. Classic HR variables (income, age,
  tenure) are weak on their own.
- `work_mode` is the only strong categorical: attrition is 11.3 % remote, 17.1 % hybrid, 23.8 % onsite.
- The signal is **almost purely additive**: XGBoost at depth 1 (no interactions) reaches 0.8355 versus
  0.8358 at depth 3.
- Neural networks are 0.002 to 0.004 AUC behind trees and have a 0.986 to 0.991 rank correlation with
  the best tree model, so they receive near-zero weight in the blend.
- The best blend adds only **+0.00017 AUC** over the best single model (bootstrap 95 % CI
  [+0.00006, +0.00029]).

![Rank correlation of OOF predictions](assets/rank_correlation.png)

## Repository structure

```
.
├── README.md             Overview, results, how to reproduce
├── EXPERIMENTS.md        Chronological experiment log (hypothesis, setup, result, takeaway)
├── SUBMISSIONS.md        Leaderboard submission log
├── insights.md           What worked, what did not, lessons learned
├── requirements.txt
├── src/
│   ├── common.py         Data loading, target encoding, shared folds, prediction saving
│   ├── features.py       Feature engineering and model-ready matrices
│   ├── train_gbm.py      LightGBM / XGBoost / CatBoost with shared CV
│   ├── tune_optuna.py    Optuna search, one study per tree depth
│   ├── train_nn.py       TabM, RealMLP, ResNet, FT-Transformer (pytabkit)
│   ├── dae_dnn_tf.py     Denoising auto-encoder + DNN (TensorFlow / Keras)
│   ├── generative.py     QDA and Gaussian-mixture classifiers
│   ├── blend.py          Non-negative logit blending + honest CV estimate
│   └── diagnostics.py    Adversarial validation, generator artifacts, duplicates
├── results/              Per-model AUC and OOF rank-correlation tables
├── assets/               Figures used in this README
└── notebooks/            Links to the Kaggle notebooks
```

## How to reproduce

1. Add the competition data to a Kaggle notebook (GPU recommended for XGBoost, CatBoost, and the
   neural networks).
2. Copy `src/` into the notebook working directory (or add it as a dataset) and install
   `requirements.txt` if needed.
3. Build the matrices and train, using the same folds everywhere:

```python
from common import load_data
from features import build_matrices
from train_gbm import cv_gbm, make_lgb, make_xgb

train, test, y, feat_cols = load_data("/kaggle/input/<competition>/train.csv",
                                      "/kaggle/input/<competition>/test.csv")
X, X_test, num_cols, cat_cols = build_matrices(train, test, feat_cols)

oof_lgb, te_lgb = cv_gbm(make_lgb(), X, X_test, y, "lgb_d3")
oof_xgb, te_xgb = cv_gbm(make_xgb(depth=1), X, X_test, y, "xgb_d1")
```

4. Repeat for the other models (each call saves `oof_<name>.npy` and `test_<name>.npy`), then blend:

```python
import numpy as np, pandas as pd
from blend import blend

names = ["lgb_d3", "lgb_d4", "xgb_d1", "cat", "lgb_base"]
oof = pd.DataFrame({n: np.load(f"oof_{n}.npy") for n in names})
tst = pd.DataFrame({n: np.load(f"test_{n}.npy") for n in names})
weights, test_pred = blend(oof, tst, y.values)
```

Blend weights found on the OOF predictions: LightGBM d4 0.35, XGBoost d1 0.26, LightGBM d3 0.15,
LightGBM baseline 0.13, CatBoost 0.11.

## Status and next steps

- [x] EDA, boosting, Optuna, neural networks, blending, adversarial validation
- [x] Denoising auto-encoder + DNN and generative classifiers implemented
- [ ] Compare with the original (small) dataset and add it to the training folds only
- [ ] Generator-artifact checks (value frequency, clipping, duplicates, row order)
- [ ] Final submission log in [SUBMISSIONS.md](SUBMISSIONS.md)

## Tech stack

Python, pandas, scikit-learn, LightGBM, XGBoost, CatBoost, Optuna, pytabkit, TensorFlow / Keras,
SciPy, matplotlib.
