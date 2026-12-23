# Submissions log

Record every leaderboard submission here. Public scores come from about 30 % of the test set and
carry noise of roughly 0.001 to 0.002 AUC, which is larger than most gains from blending.

| # | Date | Description | CV (OOF) AUC | Public LB | Private LB | Notes |
|---|---|---|---|---|---|---|
| 1 | | | | | | |

## Pre-submission checklist

- [ ] Same row order as `sample_submission.csv`; id column preserved
- [ ] Predictions are probabilities in [0, 1], no NaN
- [ ] Mean of test predictions is close to the mean of OOF predictions (about 0.178)
- [ ] Test predictions are the average of the 5 fold models
- [ ] Blend weights come from the OOF predictions of exactly these models
- [ ] Entry added to the table above, with the notebook version used

## Candidate final submissions

- 5-model blend: LightGBM d4, XGBoost d1, LightGBM d3, LightGBM baseline, CatBoost (CV 0.8362)
- 3-model blend: LightGBM d3, XGBoost d1, CatBoost (CV 0.8361), the simpler and more robust option
- Safer alternative: average several seeds of the best models
