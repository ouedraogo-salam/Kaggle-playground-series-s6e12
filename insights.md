# Insights and lessons learned

## About the data

1. **Well-being drives attrition.** Engagement and burnout alone give a univariate AUC of about 0.778;
   together with manager support they carry roughly 75 % of the LightGBM gain.
2. **Relationships are smooth and monotone.** Attrition falls from about 52 % to 2 % across engagement
   deciles and does the reverse for burnout. There are no sharp thresholds.
3. **The signal is additive.** Depth-1 trees (no interactions) lose only 0.0003 AUC against depth 3.
   The data looks like a near-linear score passed through a sigmoid, plus label noise.
4. **Remote work lowers attrition sharply** (11.3 % versus 23.8 % onsite); other categoricals barely matter.
5. **Tenure variables are redundant** (age, years at company, total experience, job level, income have
   rank correlations of 0.55 to 0.79), which helps explain why ratio features add little.

## About modelling

1. **Diversity matters more than accuracy for blending, and it must be measured.** Rank correlation of
   OOF predictions with the best model was 0.986 to 0.999 for every candidate. When that number stays
   above about 0.995, a model will not add to the blend.
2. **Weaker models can hurt an equal-weight blend.** A 50/50 average with a logistic regression lowered
   the score; fit weights instead, and constrain them to be non-negative.
3. **Neural networks did not beat trees** on clean, low-dimensional tabular data with an additive
   signal, and they did not diversify the blend enough to matter.
4. **Tune per depth.** Depth interacts with regularisation and learning rate, so one Optuna study per
   depth gives better and more varied models than tuning once and varying depth afterwards.
5. **Search cheaply, train carefully.** Subsample and high learning rate for Optuna, full data and low
   learning rate for the final fit.
6. **Honest evaluation of blends.** Score the weights with cross-validation on the OOF matrix, and use
   a paired bootstrap against the best single model to see whether a gain is real.

## About the workflow

- Fix the folds once and reuse them for every model.
- Save OOF **and test** predictions from the very first model; recomputing test predictions later is
  the most common time sink.
- Run GPU models (XGBoost, CatBoost, neural networks) and CPU models (LightGBM) in separate notebooks in
  parallel, and exchange `.npy` files.
- When ten very different models plateau at the same score, stop adding models and look for new
  information (external data, generator artifacts) instead.

## Open questions

- Does the original small dataset contain information the synthetic data distorted?
- Do value frequencies, clipping, or row order leak anything exploitable?
- Is 0.836 the label-noise ceiling? Duplicate rows with conflicting labels could estimate it.
