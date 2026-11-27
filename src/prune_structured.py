"""Structured pruning of the baseline autoencoder: keep the hidden units with the
largest L2 norm, copy their weights/BatchNorm stats, then fine-tune.
"""

import argparse

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, roc_auc_score
from tensorflow import keras
from tensorflow.keras import layers

from paths import ROOT

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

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
    """Same topology and layer names as the baseline, narrower hidden layers."""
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
    return keras.Model(inp, out, name=f"pruned_ae_{width}")


HIDDEN = [f"enc_dense_{i}" for i in range(N_HIDDEN)] + [f"dec_dense_{i}" for i in range(N_HIDDEN)]
ORDER = (
    [f"enc_dense_{i}" for i in range(N_HIDDEN)]
    + ["bottleneck_dense"]
    + [f"dec_dense_{i}" for i in range(N_HIDDEN)]
    + ["output"]
)
BN_OF = {f"enc_dense_{i}": f"enc_bn_{i}" for i in range(N_HIDDEN)}
BN_OF.update({f"dec_dense_{i}": f"dec_bn_{i}" for i in range(N_HIDDEN)})


def main(mid, sparsity, epochs, batch, lr):
    X_tr, X_va, X_te, y, inv, n_clips = load_data(mid)
    mdir = ROOT / "models" / mid
    tag = f"pruned{int(sparsity*100)}"

    base = keras.models.load_model(mdir / "baseline_autoencoder_fp32.keras", compile=False)
    width = base.get_layer("enc_dense_0").units
    new_w = int(round(width * (1 - sparsity)))
    print(f"baseline {base.count_params():,} params, width {width} -> {new_w}")

    # rank hidden units by L2 norm of incoming weights, keep top new_w
    keep = {}
    for name in HIDDEN:
        W = base.get_layer(name).get_weights()[0]  # (in, out)
        imp = np.linalg.norm(W, axis=0)
        keep[name] = np.sort(np.argsort(imp)[-new_w:])

    small = build(new_w)
    print(f"pruned   {small.count_params():,} params")

    prev = None  # kept indices of previous layer
    for name in ORDER:
        W, b = base.get_layer(name).get_weights()
        if prev is not None:
            W = W[prev, :]
        tgt = keep.get(name)
        if tgt is not None:
            W, b = W[:, tgt], b[tgt]
        small.get_layer(name).set_weights([W, b])
        # carry the matching BatchNorm statistics
        bn = BN_OF.get(name)
        if bn is not None:
            g, beta, mu, var = base.get_layer(bn).get_weights()
            small.get_layer(bn).set_weights([g[tgt], beta[tgt], mu[tgt], var[tgt]])
        elif name == "bottleneck_dense":
            small.get_layer("bottleneck_bn").set_weights(
                base.get_layer("bottleneck_bn").get_weights()
            )
        prev = tgt

    a0, f0 = evaluate(small, X_te, y, inv, n_clips)
    print(f"before fine-tuning   AUC {a0:.4f}  F1-B {f0:.4f}")

    small.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    small.fit(
        X_tr,
        X_tr,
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

    a1, f1 = evaluate(small, X_te, y, inv, n_clips)
    print(f"\n{tag}  {small.count_params():,} params")
    print(f"  AUC  {a1:.4f}   (FP32 baseline 0.9457)")
    print(f"  F1-B {f1:.4f}   floor 0.8632  ->  {'PASS' if f1 >= 0.8632 else 'FAIL'}")

    p = mdir / f"{tag}_fp32.keras"
    small.save(p)
    print(f"saved {p}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("machine_id", nargs="?", default="id_06")
    a.add_argument("--sparsity", type=float, default=0.5)
    a.add_argument("--epochs", type=int, default=60)
    a.add_argument("--batch", type=int, default=512)
    a.add_argument("--lr", type=float, default=1e-4)
    args = a.parse_args()
    main(args.machine_id, args.sparsity, args.epochs, args.batch, args.lr)
