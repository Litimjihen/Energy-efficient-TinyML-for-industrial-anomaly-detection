"""Export a pruned Keras model to FP32 TFLite and compare Keras vs TFLite scores."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, roc_auc_score
from tensorflow import keras

from paths import ROOT


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]


def f1_best(s, y):
    c = np.unique(s)
    if len(c) > 2000:
        c = np.quantile(s, np.linspace(0, 1, 2000))
    return max(f1_score(y, (s > t).astype(int)) for t in c)


def load_test(mid):
    f = ROOT / "features" / mid
    Xn = np.load(f / "X_test_normal.npy").astype("float32")
    Xa = np.load(f / "X_test_abnormal.npy").astype("float32")
    cn = np.load(f / "test_normal_clip_ids.npy")
    ca = np.load(f / "test_abnormal_clip_ids.npy")
    X = np.concatenate([Xn, Xa])
    key = np.concatenate([np.char.add("n_", cn.astype(str)), np.char.add("a_", ca.astype(str))])
    lab = np.concatenate([np.zeros(len(Xn), np.int8), np.ones(len(Xa), np.int8)])
    keys, inv = np.unique(key, return_inverse=True)
    y = np.zeros(len(keys), np.int8)
    y[inv] = lab
    return X, y, inv, len(keys)


def score_keras(m, X, y, inv, n):
    rec = m.predict(X, batch_size=2048, verbose=0)
    e = np.mean((X - rec) ** 2, axis=1)
    s = np.bincount(inv, weights=e, minlength=n) / np.bincount(inv, minlength=n)
    return roc_auc_score(y, s), f1_best(s, y)


def score_tflite(p, X, y, inv, n):
    itp = tf.lite.Interpreter(model_path=str(p))
    itp.allocate_tensors()
    di, do = itp.get_input_details()[0], itp.get_output_details()[0]
    e = np.empty(len(X))
    for k, x in enumerate(X):
        itp.set_tensor(di["index"], x[None, :].astype(np.float32))
        itp.invoke()
        r = itp.get_tensor(do["index"])[0]
        e[k] = np.mean((x - r) ** 2)
    s = np.bincount(inv, weights=e, minlength=n) / np.bincount(inv, minlength=n)
    return roc_auc_score(y, s), f1_best(s, y)


def main(mid, stem):
    mdir = ROOT / "models" / mid
    out = mdir / "tflite"
    out.mkdir(exist_ok=True)
    X, y, inv, n = load_test(mid)

    m = keras.models.load_model(mdir / f"{stem}.keras", compile=False)
    ak, fk = score_keras(m, X, y, inv, n)

    sm = out / f"{stem}_savedmodel"
    m.export(sm)
    conv = tf.lite.TFLiteConverter.from_saved_model(str(sm))
    p = out / f"{stem}.tflite"
    p.write_bytes(conv.convert())
    at, ft = score_tflite(p, X, y, inv, n)

    print(f"\n{stem}")
    print(f"  params  {m.count_params():,}")
    print(f"  keras   AUC {ak:.4f}  F1-B {fk:.4f}")
    print(f"  tflite  AUC {at:.4f}  F1-B {ft:.4f}   delta {abs(ak-at):.2e}")
    print(f"  size    {p.stat().st_size/1024:.1f} KB   sha {sha(p)}")
    print(f"  floor   0.8632 -> {'PASS' if ft >= 0.8632 else 'FAIL'}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("machine_id", nargs="?", default="id_06")
    a.add_argument("--stem", default="pruned50_fp32_0")
    args = a.parse_args()
    main(args.machine_id, args.stem)
