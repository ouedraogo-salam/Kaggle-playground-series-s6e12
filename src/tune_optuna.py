"""Optuna search for LightGBM, one study per tree depth (depth interacts with the other params).

Search on a 250k-row subsample with 3 folds and a high learning rate, then retrain the best
params on the full data with a low learning rate (see train_gbm.py).
"""
import numpy as np
import optuna
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def lgb_objective(depth, Xs, ys):
    folds = StratifiedKFold(3, shuffle=True, random_state=1)

    def objective(trial):
        p = dict(
            learning_rate=0.08, max_depth=depth,
            num_leaves=trial.suggest_int("num_leaves", 4, 2 ** depth),
            min_child_samples=trial.suggest_int("min_child_samples", 20, 500, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 100, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            min_split_gain=trial.suggest_float("min_split_gain", 0, 0.5))
        scores = []
        for tr, va in folds.split(Xs, ys):
            m = lgb.LGBMClassifier(n_estimators=3000, subsample_freq=1, random_state=42,
                                   verbose=-1, **p)
            m.fit(Xs.iloc[tr], ys.iloc[tr], eval_set=[(Xs.iloc[va], ys.iloc[va])],
                  eval_metric="auc", callbacks=[lgb.early_stopping(100, verbose=False)])
            scores.append(roc_auc_score(ys.iloc[va], m.predict_proba(Xs.iloc[va])[:, 1]))
        return float(np.mean(scores))

    return objective


def tune(X, y, depths=(3, 4, 6), n_trials=40, n_rows=250_000):
    idx = np.random.RandomState(0).choice(len(X), n_rows, replace=False)
    Xs, ys = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
    best = {}
    for d in depths:
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(lgb_objective(d, Xs, ys), n_trials=n_trials)
        best[d] = study.best_params
        print(f"depth {d}: search AUC = {study.best_value:.5f}", study.best_params)
    return best
