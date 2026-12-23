"""Blend models in logit space with non-negative weights fitted on out-of-fold predictions."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EPS = 1e-6


def to_logit(df: pd.DataFrame) -> np.ndarray:
    return logit(df.clip(EPS, 1 - EPS)).values


def fit_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Logistic regression on model logits with weights constrained to be >= 0 (free intercept)."""
    k = X.shape[1]

    def f(w):
        z = X @ w[:k] + w[k]
        r = expit(z) - y
        loss = np.mean(np.logaddexp(0, z) - y * z)
        return loss, np.r_[X.T @ r / len(y), r.mean()]

    res = minimize(f, np.r_[np.ones(k) / k, 0.0], jac=True, method="L-BFGS-B",
                   bounds=[(0, None)] * k + [(None, None)])
    w = res.x[:k]
    return w / w.sum()   # AUC only depends on ordering, so normalising is harmless


def cv_blend_auc(X: np.ndarray, y: np.ndarray, seed: int = 2026) -> float:
    """Honest estimate: fit the weights on 4 folds of the OOF matrix, score on the 5th."""
    out = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        out[va] = X[va] @ fit_weights(X[tr], y[tr])
    return roc_auc_score(y, out)


def blend(oof: pd.DataFrame, test: pd.DataFrame, y: np.ndarray):
    """Return (weights, test_probabilities). Columns of oof/test must match."""
    Lo, Lt = to_logit(oof), to_logit(test[oof.columns])
    w = fit_weights(Lo, y)
    print(dict(zip(oof.columns, w.round(3))))
    print("Blend OOF AUC (in-sample weights):", round(roc_auc_score(y, Lo @ w), 5))
    print("Blend CV AUC (honest)            :", round(cv_blend_auc(Lo, y), 5))
    return w, expit(Lt @ w)


if __name__ == "__main__":
    names = ["lgb_d3", "lgb_d4", "xgb_d1", "cat", "lgb_base"]
    y = np.load("y.npy")   # 0/1 target in the same row order as the OOF files
    oof = pd.DataFrame({n: np.load(f"oof_{n}.npy") for n in names})
    test = pd.DataFrame({n: np.load(f"test_{n}.npy") for n in names})
    w, pred = blend(oof, test, y)
    np.save("blend_test.npy", pred)
