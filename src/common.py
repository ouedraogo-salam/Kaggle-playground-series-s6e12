"""Shared helpers: data loading, target encoding, common CV folds."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

TARGET = "attrition"
SEED = 42
N_SPLITS = 5


def load_data(train_path: str, test_path: str):
    """Load train/test and return (train, test, y, feature_columns)."""
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    feat_cols = [c for c in train.columns if c != TARGET and c in test.columns]
    y = train[TARGET].astype(str).str.lower().isin(["yes", "1", "true"]).astype(int)
    return train, test, y, feat_cols


def make_folds() -> StratifiedKFold:
    """The SAME folds are used for every model so OOF predictions can be blended."""
    return StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)


def save_predictions(name: str, oof: np.ndarray, test_pred: np.ndarray, out_dir: str = "."):
    """One oof_<name>.npy and one test_<name>.npy per model (same row order as the inputs)."""
    np.save(f"{out_dir}/oof_{name}.npy", oof)
    np.save(f"{out_dir}/test_{name}.npy", test_pred)
