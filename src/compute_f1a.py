"""Evaluate every TFLite variant (FP32 / INT8, pruned, KD) with the same code path:
AUC-ROC, F1-A (val-percentile threshold) and F1-B (best threshold on test).
"""

import argparse

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, roc_auc_score

from paths import ROOT

PCT = 90

MODELS = [
    "baseline_autoencoder_fp32",
    "baseline_autoencoder_int8_full",
    "pruned50_structured",
    "pruned50_int8_full",
    "pruned70_structured",
    "pruned70_int8_full",
    "kd38",
    "kd38_int8_full",
    "scratch38",
]


def clip_scores(errs, ids, n):
    return np.bincount(ids, weights=errs, minlength=n) / np.bincount(ids, minlength=n)


def run(path, X):
    itp = tf.lite.Interpreter(model_path=str(path))
    itp.allocate_tensors()
    di, do = itp.get_input_details()[0], itp.get_output_details()[0]
    si, zi = di["quantization"]
    so, zo = do["quantization"]
    q = di["dtype"] == np.int8
    e = np.empty(len(X))
    for k, x in enumerate(X):
        if q:
            itp.set_tensor(
                di["index"], np.clip(np.round(x / si + zi), -128, 127).astype(np.int8)[None, :]
            )
            itp.invoke()
            r = (itp.get_tensor(do["index"])[0].astype(np.float32) - zo) * so
        else:
            itp.set_tensor(di["index"], x[None, :].astype(np.float32))
            itp.invoke()
            r = itp.get_tensor(do["index"])[0]
        e[k] = np.mean((x - r) ** 2)
    return e


def f1_best(s, y):
    c = np.unique(s)
    if len(c) > 2000:
        c = np.quantile(s, np.linspace(0, 1, 2000))
    return max(f1_score(y, (s > t).astype(int)) for t in c)


def main(mid):
    f = ROOT / "features" / mid
    tdir = ROOT / "models" / mid / "tflite"

    X_va = np.load(f / "X_val.npy").astype("float32")
    v_ids = np.load(f / "val_clip_ids.npy")
    n_val = int(v_ids.max()) + 1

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
    n_te = len(keys)

    print(f"val {n_val} clips | test {n_te} clips ({int(y.sum())} abnormal)\n")
    print(f"{'model':32s} {'AUC':>7s} {'F1-A':>7s} {'F1-B':>7s} {'thr':>10s}")
    print("-" * 68)

    for name in MODELS:
        p = tdir / f"{name}.tflite"
        if not p.exists():
            print(f"{name:32s}   MISSING")
            continue
        sv = clip_scores(run(p, X_va), v_ids, n_val)
        thr = np.percentile(sv, PCT)
        st = clip_scores(run(p, X_te), inv, n_te)
        auc = roc_auc_score(y, st)
        f1a = f1_score(y, (st > thr).astype(int))
        f1b = f1_best(st, y)
        print(f"{name:32s} {auc:7.4f} {f1a:7.4f} {f1b:7.4f} {thr:10.5f}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("machine_id", nargs="?", default="id_06")
    main(a.parse_args().machine_id)
