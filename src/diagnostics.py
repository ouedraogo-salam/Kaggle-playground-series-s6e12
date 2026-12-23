"""Diagnostics: adversarial validation, generator artifacts, original-dataset checks."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def adversarial_auc(train: pd.DataFrame, test: pd.DataFrame, feat_cols, cat_cols) -> float:
    """AUC of a classifier separating train from test. ~0.50 means no distribution shift."""
    A = pd.concat([train[feat_cols].assign(is_test=0), test[feat_cols].assign(is_test=1)],
                  ignore_index=True)
    for c in cat_cols:
        A[c] = A[c].astype("category")
    ya = A.pop("is_test")
    oof = np.zeros(len(A))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(A, ya):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, verbose=-1)
        m.fit(A.iloc[tr], ya.iloc[tr])
        oof[va] = m.predict_proba(A.iloc[va])[:, 1]
    return roc_auc_score(ya, oof)


def numeric_profile(df: pd.DataFrame, num_cols) -> pd.DataFrame:
    """Distinct values, decimals, bounds and clipping share for each numeric column."""
    def n_dec(s):
        for d in range(5):
            if np.allclose(s, s.round(d), atol=1e-9):
                return d
        return ">4"
    return pd.DataFrame({c: dict(nunique=df[c].nunique(), decimals=n_dec(df[c]),
                                 min=df[c].min(), max=df[c].max(),
                                 share_at_min=(df[c] == df[c].min()).mean(),
                                 share_at_max=(df[c] == df[c].max()).mean())
                         for c in num_cols}).T


def count_encoding_auc(train, test, y, feat_cols, num_cols) -> pd.Series:
    """Does the frequency of a value carry signal? (a typical synthetic-data artifact)"""
    allv = pd.concat([train[feat_cols], test[feat_cols]])
    cnt = pd.DataFrame({f"cnt_{c}": train[c].map(allv[c].value_counts()) for c in num_cols})
    return cnt.apply(lambda s: roc_auc_score(y, s)).sort_values()


def row_order_checks(y: pd.Series, block: int = 70_000) -> dict:
    """Is the target related to the row index (possible leak)?"""
    idx = np.arange(len(y))
    return dict(auc_index=roc_auc_score(y, idx), autocorr_lag1=y.autocorr(1),
                rate_by_block=y.groupby(idx // block).mean().round(4).tolist())


def duplicate_stats(train, test, y, feat_cols) -> dict:
    """Duplicated feature rows, label conflicts, and train/test overlap."""
    dup = train.duplicated(subset=feat_cols, keep=False)
    out = dict(duplicated_rows=int(dup.sum()))
    if dup.sum():
        conf = train[dup].assign(y=y[dup]).groupby(feat_cols)["y"].nunique()
        out["share_conflicting_groups"] = float((conf > 1).mean())
    h = lambda d: pd.util.hash_pandas_object(d[feat_cols], index=False)
    out["test_rows_seen_in_train"] = int(h(test).isin(h(train)).sum())
    return out
