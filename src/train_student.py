"""Train a narrow student autoencoder, either from scratch or by knowledge
distillation from the FP32 baseline (teacher).
"""

import argparse

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, roc_auc_score
from tensorflow import keras
from tensorflow.keras import layers

from paths import ROOT

SEED, FLOOR = 42, 0.8632
IN_DIM, BOTTLENECK, N_HIDDEN = 640, 8, 4


def f1_best(s, y):
    c = np.unique(s)
    if len(c) > 2000:
        c = np.quantile(s, np.linspace(0, 1, 2000))
    return max(f1_score(y, (s > t).astype(int)) for t in c)


def load_data(mid):
    f = ROOT / "features" / mid
    X_tr = np.load(f / "X_train.npy").astype("float32")
    X_va = np.load(f / "X_val.npy").astype("float32")
    Xn = np.load(f / "X_test_normal.npy").astype("float32")
    Xa = np.load(f / "X_test_abnormal.npy").astype("float32")
    cn = np.load(f / "test_normal_clip_ids.npy")
    ca = np.load(f / "test_abnormal_clip_ids.npy")
    X_te = np.concatenate([Xn, Xa])
    key = np.concatenate([np.char.add("n_", cn.astype(str)), np.char.add("a_", ca.astype(str))])
    lab = np.concatenate([np.zeros(len(Xn), np.int8), np.ones(len(Xa), np.int8)])
    keys, inv = np.unique(key, return_inverse=True)
    y = np.zeros(len(keys), np.int8)
    y[inv] = lab
    return X_tr, X_va, X_te, y, inv, len(keys)


def evaluate(m, X, y, inv, n):
    rec = m.predict(X, batch_size=2048, verbose=0)
    e = np.mean((X - rec) ** 2, axis=1)
    s = np.bincount(inv, weights=e, minlength=n) / np.bincount(inv, minlength=n)
    return roc_auc_score(y, s), f1_best(s, y)


def build(width):
    inp = keras.Input(shape=(IN_DIM,), name="input")
    x = inp
    for i in range(N_HIDDEN):
        x = layers.Dense(width, name=f"enc_dense_{i}")(x)
        x = layers.BatchNormalization(name=f"enc_bn_{i}")(x)
        x = layers.ReLU(name=f"enc_relu_{i}")(x)
    x = layers.Dense(BOTTLENECK, name="bottleneck_dense")(x)
    x = layers.BatchNormalization(name="bottleneck_bn")(x)
    x = layers.ReLU(name="bottleneck_relu")(x)
    for i in range(N_HIDDEN):
        x = layers.Dense(width, name=f"dec_dense_{i}")(x)
        x = layers.BatchNormalization(name=f"dec_bn_{i}")(x)
        x = layers.ReLU(name=f"dec_relu_{i}")(x)
    out = layers.Dense(IN_DIM, activation="linear", name="output")(x)
    return keras.Model(inp, out, name=f"student_{width}")


def main(mid, width, mode, alpha, epochs, batch, lr):
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    X_tr, X_va, X_te, y, inv, n = load_data(mid)
    mdir = ROOT / "models" / mid

    if mode == "kd":
        teacher = keras.models.load_model(mdir / "baseline_autoencoder_fp32.keras", compile=False)
        # alpha*MSE(s,x) + (1-alpha)*MSE(s,teacher(x)) == MSE(s, alpha*x + (1-alpha)*teacher(x)) + const
        Y_tr = teacher.predict(X_tr, batch_size=2048, verbose=0)
        Y_tr *= 1 - alpha
        Y_tr += alpha * X_tr
        print(f"KD targets built, alpha={alpha}")
    else:
        Y_tr = X_tr

    m = build(width)
    print(f"{mode}{width}: {m.count_params():,} params")
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    # validation monitors true reconstruction of the input for BOTH modes -> same selection criterion
    m.fit(
        X_tr,
        Y_tr,
        validation_data=(X_va, X_va),
        epochs=epochs,
        batch_size=batch,
        verbose=2,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            )
        ],
    )

    auc, f1b = evaluate(m, X_te, y, inv, n)
    print(
        f"\n{mode}{width}  AUC {auc:.4f}  F1-B {f1b:.4f}  -> {'PASS' if f1b >= FLOOR else 'FAIL'}"
    )
    p = mdir / f"{mode}{width}.keras"
    m.save(p)
    print(f"saved {p}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("machine_id", nargs="?", default="id_06")
    a.add_argument("--width", type=int, default=38)
    a.add_argument("--mode", choices=["scratch", "kd"], default="kd")
    a.add_argument("--alpha", type=float, default=0.5)
    a.add_argument("--epochs", type=int, default=100)
    a.add_argument("--batch", type=int, default=512)
    a.add_argument("--lr", type=float, default=1e-3)
    args = a.parse_args()
    main(args.machine_id, args.width, args.mode, args.alpha, args.epochs, args.batch, args.lr)
