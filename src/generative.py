"""Generative classifiers: class-conditional densities + Bayes rule (QDA, per-class Gaussian mixture).

Outputs are log-likelihood-ratio scores (not calibrated probabilities), which is fine for AUC
and for rank-based or logit-space blending after a sigmoid.
"""
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import QuantileTransformer

from common import make_folds


def quantile_normalise(train_num: pd.DataFrame, test_num: pd.DataFrame):
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                             subsample=300_000, random_state=0)
    qt.fit(pd.concat([train_num, test_num]))
    return qt.transform(train_num), qt.transform(test_num)


def gen_oof(kind: str, Ztr, Zte, y: pd.Series, n_comp: int = 4):
    oof, te = np.zeros(len(y)), np.zeros(len(Zte))
    folds = make_folds()
    for tr, va in folds.split(Ztr, y):
        if kind == "qda":
            m = QuadraticDiscriminantAnalysis(reg_param=0.01).fit(Ztr[tr], y.iloc[tr])
            s_va, s_te = m.decision_function(Ztr[va]), m.decision_function(Zte)
        else:
            g = {k: GaussianMixture(n_comp, covariance_type="full", reg_covar=1e-4, random_state=0)
                    .fit(Ztr[tr][y.iloc[tr].values == k]) for k in (0, 1)}
            prior = np.log(y.iloc[tr].mean() / (1 - y.iloc[tr].mean()))

            def score(Z):
                return g[1].score_samples(Z) - g[0].score_samples(Z) + prior

            s_va, s_te = score(Ztr[va]), score(Zte)
        oof[va] = s_va
        te += s_te / folds.n_splits
    print(f"{kind}: OOF AUC = {roc_auc_score(y, oof):.5f}")
    return oof, te
