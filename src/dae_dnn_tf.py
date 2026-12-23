"""Denoising auto-encoder (swap noise) + DNN classifier, TensorFlow / Keras.

1. Pre-train a DAE on train + test features (no labels) with swap noise.
2. Feed the concatenated hidden activations (plus the raw input) to a small DNN classifier,
   trained on the same 5 folds as every other model.
Tested on synthetic data with TensorFlow 2.22 / Keras 3.16 (AdamW needs TensorFlow >= 2.11).
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from common import make_folds, save_predictions


def prepare_inputs(full: pd.DataFrame, num_cols, cat_cols):
    """Quantile-normalise numerics, one-hot categoricals; one noise 'group' per original variable."""
    Xn = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                             subsample=300_000, random_state=0).fit_transform(full[num_cols])
    ohe = OneHotEncoder(sparse_output=False, dtype=np.float32)
    Xc = ohe.fit_transform(full[cat_cols].astype(str))
    X = np.hstack([Xn, Xc]).astype(np.float32)
    groups = list(range(len(num_cols)))
    for gi, cats in enumerate(ohe.categories_):
        groups += [len(num_cols) + gi] * len(cats)
    return X, groups


def make_swap_noise_layer(X: np.ndarray, groups):
    """Swap noise: each variable is replaced, with probability p, by the value of a random row."""
    N, D = X.shape
    G = max(groups) + 1
    groups_t = tf.constant(groups, dtype=tf.int32)
    table = tf.constant(X)

    class SwapNoise(layers.Layer):
        def __init__(self, p, **kw):
            super().__init__(**kw)
            self.p = p

        def call(self, x, training=None):
            if not training:
                return x
            B = tf.shape(x)[0]
            m = tf.gather(tf.random.uniform((B, G)) < self.p, groups_t, axis=1)
            rows = tf.gather(tf.random.uniform((B, G), 0, N, dtype=tf.int32), groups_t, axis=1)
            cols = tf.broadcast_to(tf.range(D), tf.shape(rows))
            donor = tf.gather_nd(table, tf.stack([rows, cols], axis=-1))
            return tf.where(m, donor, x)

    return SwapNoise


def train_dae(X, groups, hidden=512, noise=0.15, epochs=20, batch_size=2048):
    N, D = X.shape
    SwapNoise = make_swap_noise_layer(X, groups)
    d1, d2, d3 = (layers.Dense(hidden, activation="relu") for _ in range(3))
    dec = layers.Dense(D)
    inp = keras.Input((D,))
    dae = keras.Model(inp, dec(d3(d2(d1(SwapNoise(noise)(inp))))))     # noisy path -> reconstruction
    e1 = d1(inp); e2 = d2(e1); e3 = d3(e2)
    encoder = keras.Model(inp, [e1, e2, e3])                              # clean path, shared weights
    lr = keras.optimizers.schedules.ExponentialDecay(1e-3, decay_steps=max(N // batch_size, 1),
                                                     decay_rate=0.9, staircase=True)
    dae.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    dae.fit(X, X, batch_size=batch_size, epochs=epochs, shuffle=True, verbose=2)
    return encoder, SwapNoise


def build_dnn(encoder, SwapNoise, D, finetune=False, noise=0.05):
    enc = keras.models.clone_model(encoder)
    enc.set_weights(encoder.get_weights())
    enc.trainable = finetune
    x = keras.Input((D,))
    xn = SwapNoise(noise)(x)
    h = layers.Concatenate()([*enc(xn), xn])
    h = layers.Dropout(0.3)(layers.Dense(256, activation="relu")(h))
    h = layers.Dropout(0.3)(layers.Dense(128, activation="relu")(h))
    model = keras.Model(x, layers.Dense(1, activation="sigmoid")(h))
    model.compile(optimizer=keras.optimizers.AdamW(1e-3, weight_decay=1e-4),
                  loss="binary_crossentropy", metrics=[keras.metrics.AUC(name="auc")])
    return model


def run_dae_dnn(X, groups, n_train, y, name="dae_dnn", out_dir=".", dae_epochs=20, dnn_epochs=25):
    keras.utils.set_random_seed(42)
    D = X.shape[1]
    encoder, SwapNoise = train_dae(X, groups, epochs=dae_epochs)
    Xtr, Xte, ytr = X[:n_train], X[n_train:], np.asarray(y)
    oof, pred_test = np.zeros(n_train), np.zeros(len(Xte))
    folds = make_folds()
    for k, (tr, va) in enumerate(folds.split(Xtr, ytr)):
        model = build_dnn(encoder, SwapNoise, D)
        model.fit(Xtr[tr], ytr[tr], validation_data=(Xtr[va], ytr[va]), batch_size=2048,
                  epochs=dnn_epochs, verbose=2,
                  callbacks=[keras.callbacks.EarlyStopping("val_auc", mode="max", patience=4,
                                                           restore_best_weights=True),
                             keras.callbacks.ReduceLROnPlateau("val_auc", mode="max",
                                                               factor=0.5, patience=1)])
        oof[va] = model.predict(Xtr[va], batch_size=8192, verbose=0).ravel()
        pred_test += model.predict(Xte, batch_size=8192, verbose=0).ravel() / folds.n_splits
        print(f"fold {k}: AUC = {roc_auc_score(ytr[va], oof[va]):.5f}")
    print(f"{name}: OOF AUC = {roc_auc_score(ytr, oof):.5f}")
    save_predictions(name, oof, pred_test, out_dir)
    return oof, pred_test
