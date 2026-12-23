# Experiments log

All scores are 5-fold out-of-fold (OOF) ROC AUC with the same stratified folds unless stated.
Entries marked *pending* have been implemented but their results are not recorded yet.

| ID | Experiment | Setup | Result | Takeaway |
|---|---|---|---|---|
| E01 | LightGBM baseline | Raw features, early stopping | 0.8351 | Strong starting point; burnout and engagement dominate gain |
| E02 | Feature engineering | 12 composite and ratio features | LightGBM 0.8354 / LogReg 0.8313 | FE adds only +0.0003; trees already capture interactions |
| E03 | 50/50 blend of LogReg and LightGBM | Rank average | 0.8345 | Equal-weight blending with a weaker model hurts |
| E04 | Adversarial validation | LightGBM, train vs test | 0.5013 | No distribution shift; local CV is trustworthy |
| E05 | Shallow trees | LightGBM depth 3/4/6, XGBoost depth 1/2/3/4/6, with Optuna tuning | LightGBM d3 0.8360, XGBoost d3 0.8358, XGBoost d1 0.8355 | Signal is additive; depth barely matters |
| E06 | CatBoost | Native categoricals, depth 6 | 0.8357 | On par with tuned boosting |
| E07 | Logistic regression with splines | 10 spline-expanded variables + one-hot | 0.8330 | Captures most of the curvature; weaker than trees |
| E08 | Tabular neural networks | pytabkit: FT-Transformer, RealMLP, TabM, ResNet | 0.8337 / 0.8334 / 0.8332 / 0.8323 | 0.002 to 0.004 behind trees; rank corr. 0.986 to 0.991 with LightGBM d3 |
| E09 | Blend of 5 tree models | Non-negative logit weights, 5-fold CV on OOF | 0.8362 (+0.00017 vs best single) | Real but negligible gain |
| E10 | Blend with all 16 models | Same method | 0.8362 | Neural nets and splines get ~zero weight |
| E11 | Denoising auto-encoder + DNN (TensorFlow) | Swap noise 0.15, 3x512 encoder, frozen features | *pending* | Last model family to test for diversity |
| E12 | Generative classifiers | QDA, per-class Gaussian mixture | *pending* | Different inductive bias; expected weaker alone |
| E13 | Original dataset | Compare distributions, add to training folds only, sample weights 1/10/50 | *pending* | Only external information source |
| E14 | Generator artifacts | Value frequency, clipping, duplicates, row-order leak | *pending* | Could reveal exploitable structure |

## Blend details (E09)

| Model | Weight |
|---|---|
| LightGBM depth 4 | 0.35 |
| XGBoost depth 1 | 0.26 |
| LightGBM depth 3 | 0.15 |
| LightGBM baseline | 0.13 |
| CatBoost | 0.11 |

Simpler alternative with three models (LightGBM d3 0.57, XGBoost d1 0.26, CatBoost 0.17): 0.8361.

## Method notes

- Tuning: one Optuna study per tree depth on a 250k-row subsample, 3 folds, learning rate 0.08,
  about 40 trials; final models retrained on all folds with learning rate 0.03.
- Weights are fitted on the OOF predictions, so the in-sample blend score is slightly optimistic;
  the cross-validated estimate (fit weights on 4 folds, score on the 5th) is the one reported.
