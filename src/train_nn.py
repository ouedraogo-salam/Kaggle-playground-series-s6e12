"""Tabular neural networks via pytabkit (GPU): TabM, RealMLP, ResNet, FT-Transformer.

Class names can differ between pytabkit versions; check the pytabkit docs if an import fails.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from common import make_folds, save_predictions


def run_nn(make_model, X, X_test, y, cat_cols, name, out_dir="."):
    oof, pred_test = np.zeros(len(X)), np.zeros(len(X_test))
    folds = make_folds()
    for k, (tr, va) in enumerate(folds.split(X, y)):
        model = make_model()
        model.fit(X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va], cat_col_names=cat_cols)
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        pred_test += model.predict_proba(X_test)[:, 1] / folds.n_splits
        print(f"{name} fold {k}: AUC = {roc_auc_score(y.iloc[va], oof[va]):.5f}")
    print(f"{name}: OOF AUC = {roc_auc_score(y, oof):.5f}")
    save_predictions(name, oof, pred_test, out_dir)
    return oof, pred_test


if __name__ == "__main__":
    from pytabkit import (RealMLP_TD_Classifier, TabM_D_Classifier,
                          Resnet_RTDL_D_Classifier, FTT_D_Classifier)
    kw = dict(device="cuda", val_metric_name="1-auc_ovr", random_state=42, verbosity=1)
    MODELS = {
        "tabm": lambda: TabM_D_Classifier(n_epochs=30, batch_size=2048, **kw),
        "realmlp": lambda: RealMLP_TD_Classifier(n_epochs=30, batch_size=1024, **kw),
        "resnet": lambda: Resnet_RTDL_D_Classifier(n_epochs=30, batch_size=2048, **kw),
        "ftt": lambda: FTT_D_Classifier(n_epochs=20, batch_size=1024, **kw),
    }
    print("Import this module from a notebook and call run_nn(...) with the matrices "
          "from features.build_matrices.")
