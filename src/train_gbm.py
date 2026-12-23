"""Gradient-boosting models: LightGBM, XGBoost, CatBoost with shared 5-fold CV."""
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from common import make_folds, save_predictions

# Shallow, regularised trees work best: the signal is mostly additive.
LGB_PARAMS = dict(learning_rate=0.03, num_leaves=8, max_depth=3, min_child_samples=200,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10,
                  n_estimators=6000, random_state=42, verbose=-1)


def make_lgb(**overrides):
    return lambda: lgb.LGBMClassifier(**{**LGB_PARAMS, **overrides},
                                      callbacks=[lgb.early_stopping(200, verbose=False)])


def make_xgb(depth: int, device: str = "cuda"):
    return lambda: xgb.XGBClassifier(
        n_estimators=6000, learning_rate=0.03, max_depth=depth, min_child_weight=50,
        subsample=0.8, colsample_bytree=0.6, reg_lambda=10, reg_alpha=1, tree_method="hist",
        device=device, enable_categorical=True, eval_metric="auc", early_stopping_rounds=200,
        random_state=42, n_jobs=-1)


def cv_gbm(make_model, X, X_test, y, name, out_dir="."):
    """5-fold CV; returns out-of-fold predictions and fold-averaged test predictions."""
    oof, pred_test = np.zeros(len(X)), np.zeros(len(X_test))
    folds = make_folds()
    for tr, va in folds.split(X, y):
        model = make_model()
        model.fit(X.iloc[tr], y.iloc[tr], eval_set=[(X.iloc[va], y.iloc[va])])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        pred_test += model.predict_proba(X_test)[:, 1] / folds.n_splits
    print(f"{name}: OOF AUC = {roc_auc_score(y, oof):.5f}")
    save_predictions(name, oof, pred_test, out_dir)
    return oof, pred_test


def make_catboost(cat_cols):
    from catboost import CatBoostClassifier
    return lambda: CatBoostClassifier(iterations=4000, learning_rate=0.05, depth=6,
                                      eval_metric="AUC", cat_features=cat_cols,
                                      early_stopping_rounds=200, random_seed=42, verbose=0)
